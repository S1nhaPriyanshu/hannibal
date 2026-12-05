"""Closed-loop ``llama-bench`` trial generator, runner, and ranker."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from hannibal.autotune.models import TrialConfig, TrialResult, TunedProfile
from hannibal.autotune.store import ProfileStore
from hannibal.gguf.geometry import build_geometry
from hannibal.gguf.reader import read_header
from hannibal.gguf.sources import LocalSource
from hannibal.probe.models import SystemProfile
from hannibal.runtime.thrash import ThrashMonitor
from hannibal.solver import SolverOptions, SolverResult, solve
from hannibal.solver.models import WorkloadProfile


def generate_trials(
    solver_result: SolverResult,
    profile: SystemProfile,
    options: SolverOptions,
    n_layers: int = 48,
) -> list[TrialConfig]:
    """Generate deduplicated ``llama-bench`` trial configs from feasible solver candidates."""
    trials: list[TrialConfig] = []
    seen: set[tuple] = set()

    def _add(cfg: TrialConfig) -> None:
        key = (
            cfg.strategy,
            cfg.n_cpu_moe,
            cfg.cpu_moe,
            cfg.moe_cache_mib,
            cfg.moe_cache_cpu_share,
            cfg.threads,
        )
        if key not in seen:
            seen.add(key)
            trials.append(cfg)

    for cand in solver_result.candidates:
        if not cand.feasible:
            continue
        if cand.strategy == "full_gpu":
            _add(
                TrialConfig(
                    strategy="full_gpu",
                    label="Full GPU",
                    threads=cand.threads,
                    ctx=cand.ctx,
                    cache_type_k=cand.cache_type_k,
                    cache_type_v=cand.cache_type_v,
                )
            )
        elif cand.strategy == "layer_split" and cand.n_cpu_moe is not None:
            n = cand.n_cpu_moe
            for n_var in (n, max(1, n - 2), min(n_layers, n + 2)):
                _add(
                    TrialConfig(
                        strategy="layer_split",
                        label=f"Layer Split (-ncmoe {n_var}, {cand.threads}T)",
                        n_cpu_moe=n_var,
                        threads=cand.threads,
                        ctx=cand.ctx,
                        cache_type_k=cand.cache_type_k,
                        cache_type_v=cand.cache_type_v,
                    )
                )
            half_t = max(1, cand.threads // 2)
            _add(
                TrialConfig(
                    strategy="layer_split",
                    label=f"Layer Split (-ncmoe {n}, {half_t}T)",
                    n_cpu_moe=n,
                    threads=half_t,
                    ctx=cand.ctx,
                    cache_type_k=cand.cache_type_k,
                    cache_type_v=cand.cache_type_v,
                )
            )
        elif cand.strategy == "lru_cache" and cand.moe_cache_mib is not None:
            x = cand.moe_cache_mib
            for x_var in (x, max(64, x - 512)):
                _add(
                    TrialConfig(
                        strategy="lru_cache",
                        label=f"LRU Cache ({x_var} MiB)",
                        cpu_moe=True,
                        moe_cache_mib=x_var,
                        moe_cache_cpu_share=cand.moe_cache_cpu_share,
                        threads=cand.threads,
                        ctx=cand.ctx,
                        cache_type_k=cand.cache_type_k,
                        cache_type_v=cand.cache_type_v,
                    )
                )
            if profile.runtime.capabilities.get("moe_cache_cpu_share", False):
                _add(
                    TrialConfig(
                        strategy="lru_cache",
                        label=f"LRU Cache ({x} MiB, share=0.1)",
                        cpu_moe=True,
                        moe_cache_mib=x,
                        moe_cache_cpu_share=0.1,
                        threads=cand.threads,
                        ctx=cand.ctx,
                        cache_type_k=cand.cache_type_k,
                        cache_type_v=cand.cache_type_v,
                    )
                )

    return trials


def parse_llama_bench_json(text: str) -> tuple[float, float]:
    """Parse ``llama-bench -o json`` output into ``(prompt_tok_s, decode_tok_s)``."""
    data = json.loads(text)
    if not isinstance(data, list):
        raise ValueError("Expected JSON array from llama-bench")
    prompt_tps = 0.0
    decode_tps = 0.0
    for row in data:
        if not isinstance(row, dict):
            continue
        n_prompt = int(row.get("n_prompt", 0) or 0)
        n_gen = int(row.get("n_gen", 0) or 0)
        avg_ts = float(row.get("avg_ts", 0.0) or 0.0)
        if n_prompt > 0 and n_gen == 0:
            prompt_tps = avg_ts
        elif n_gen > 0 and n_prompt == 0:
            decode_tps = avg_ts
    return round(prompt_tps, 2), round(decode_tps, 2)


def _build_bench_cmd(
    bench_path: Path,
    gguf_path: Path,
    trial: TrialConfig,
    prompt_tokens: int,
    gen_tokens: int,
) -> list[str]:
    cmd = [
        str(bench_path),
        "-m",
        str(gguf_path),
        "-p",
        str(prompt_tokens),
        "-n",
        str(gen_tokens),
        "-t",
        str(trial.threads),
        "-ctk",
        trial.cache_type_k,
        "-ctv",
        trial.cache_type_v,
        "-o",
        "json",
    ]
    if trial.n_cpu_moe is not None:
        cmd.extend(["-ncmoe", str(trial.n_cpu_moe)])
    if trial.cpu_moe:
        cmd.append("--cpu-moe")
    if trial.moe_cache_mib is not None:
        cmd.extend(["--moe-cache-mib", str(trial.moe_cache_mib)])
    if trial.moe_cache_cpu_share is not None:
        cmd.extend(["--moe-cache-cpu-share", str(trial.moe_cache_cpu_share)])
    cmd.extend(trial.extra_args)
    return cmd


def run_bench_trial(
    bench_path: Path,
    gguf_path: Path,
    trial: TrialConfig,
    prompt_tokens: int = 256,
    gen_tokens: int = 64,
    thrash_threshold: float = 50.0,
    timeout_s: float = 120.0,
    runner: Callable[[list[str], TrialConfig], TrialResult] | None = None,
) -> TrialResult:
    """Execute one ``llama-bench`` trial while monitoring ``majflt/s``."""
    cmd = _build_bench_cmd(bench_path, gguf_path, trial, prompt_tokens, gen_tokens)
    if runner is not None:
        return runner(cmd, trial)

    env = os.environ.copy()
    lib_dir = str(bench_path.parent)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir

    t0 = time.monotonic()
    mon = ThrashMonitor(threshold_per_sec=thrash_threshold)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        while proc.poll() is None:
            mon.sample(proc.pid)
            if mon.thrashing:
                with contextlib.suppress(Exception):
                    proc.terminate()
                return TrialResult(
                    config=trial,
                    ok=False,
                    rejected_reason=f"Thrashing detected ({mon.peak_majflt_per_sec} majflt/s)",
                    peak_majflt_per_sec=mon.peak_majflt_per_sec,
                    thrashing=True,
                    duration_s=round(time.monotonic() - t0, 2),
                )
            if (time.monotonic() - t0) > timeout_s:
                with contextlib.suppress(Exception):
                    proc.kill()
                return TrialResult(
                    config=trial,
                    ok=False,
                    rejected_reason=f"Timeout after {timeout_s}s",
                    peak_majflt_per_sec=mon.peak_majflt_per_sec,
                    duration_s=round(time.monotonic() - t0, 2),
                )
            time.sleep(0.25)

        stdout, stderr = proc.communicate(timeout=5.0)
        dur = round(time.monotonic() - t0, 2)
        if proc.returncode != 0:
            return TrialResult(
                config=trial,
                ok=False,
                rejected_reason=f"llama-bench exited {proc.returncode}: {stderr.strip()[:200]}",
                peak_majflt_per_sec=mon.peak_majflt_per_sec,
                duration_s=dur,
            )
        p_tps, d_tps = parse_llama_bench_json(stdout)
        return TrialResult(
            config=trial,
            ok=True,
            prompt_tok_s=p_tps,
            decode_tok_s=d_tps,
            peak_majflt_per_sec=mon.peak_majflt_per_sec,
            thrashing=False,
            duration_s=dur,
        )
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            proc.kill()
        return TrialResult(
            config=trial,
            ok=False,
            rejected_reason=str(exc),
            peak_majflt_per_sec=mon.peak_majflt_per_sec,
            duration_s=round(time.monotonic() - t0, 2),
        )


def rank_trials(trials: list[TrialResult], workload: WorkloadProfile) -> TrialResult | None:
    """Select the winning non-thrashing trial for ``workload``."""
    valid = [t for t in trials if t.ok and not t.thrashing]
    if not valid:
        return None

    def _score(t: TrialResult) -> float:
        if workload == "decode":
            return t.decode_tok_s
        if workload == "prefill":
            return t.prompt_tok_s
        return 0.7 * t.decode_tok_s + 0.3 * t.prompt_tok_s

    return max(valid, key=_score)


def autotune(
    gguf_path: Path | str,
    profile: SystemProfile,
    options: SolverOptions | None = None,
    store: ProfileStore | None = None,
    bench_path: Path | str | None = None,
    thrash_threshold: float = 50.0,
    runner: Callable[[list[str], TrialConfig], TrialResult] | None = None,
) -> TunedProfile:
    """Run a closed-loop ``llama-bench`` sweep and persist the winning profile."""
    opts = options or SolverOptions()
    p = Path(gguf_path).expanduser()
    resolved_bench = Path(bench_path) if bench_path else (
        Path(profile.runtime.bench_path) if profile.runtime.bench_path else None
    )
    if runner is None and (resolved_bench is None or not resolved_bench.is_file()):
        raise RuntimeError(
            "llama-bench not found. Pass --llama-bench or run 'hannibal runtime install'."
        )

    with LocalSource(p) as src:
        geom = build_geometry(read_header(src))

    solver_res = solve(geom, profile, options=opts)
    trials = generate_trials(solver_res, profile, opts, n_layers=geom.n_layers)

    results: list[TrialResult] = []
    b_path = resolved_bench or Path("llama-bench")
    for cfg in trials:
        res = run_bench_trial(
            b_path,
            p,
            cfg,
            thrash_threshold=thrash_threshold,
            runner=runner,
        )
        results.append(res)

    winner = rank_trials(results, opts.workload)
    tuned = TunedProfile(
        fingerprint=profile.fingerprint,
        model_id=p.stem,
        arch=geom.arch,
        ctx=opts.ctx,
        workload=opts.workload,
        winner=winner,
        all_trials=results,
        timestamp=time.time(),
    )
    if winner is not None:
        (store or ProfileStore()).save(tuned)
    return tuned
