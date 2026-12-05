# Security Policy

## Reporting a Vulnerability
Please report security vulnerabilities privately via GitHub Security Advisories rather than opening a public issue.

## Security Design Notes
- Hannibal binds local proxy and Web UI servers to `127.0.0.1` by default.
- Hugging Face tokens (`huggingface_hub.get_token()`) are never logged or written to disk caches.
- Archive extraction in `hannibal.runtime.downloader` validates all member paths against path traversal.
