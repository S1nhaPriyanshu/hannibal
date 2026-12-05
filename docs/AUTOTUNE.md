# Closed-Loop Auto-Tuner (`hannibal.autotune`)

```bash
hannibal tune /path/to/model.gguf --ctx 8192 --workload decode
hannibal profiles
```

1. **Trial Generation**: Uses `hannibal.solver.solve()` to generate deduplicated `llama-bench` trials across feasible strategies:
   - Strategy A (`-ncmoe N`, `N-2`, `N+2`, and half-thread `-t`)
   - Strategy B (`--cpu-moe --moe-cache-mib X`, `X-512`, and `0.1` CPU share if supported)
2. **Thrash Rejection**: Polls `/proc/<pid>/stat` (`majflt/s`) during every trial and immediately terminates & rejects any trial exceeding `--thrash-threshold` (default `50.0` faults/sec).
3. **Profile DB**: Persists the winning configuration to `~/.local/share/hannibal/profiles.json` keyed by `(hardware_fingerprint, model_id, ctx, workload)`.
