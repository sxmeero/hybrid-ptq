# Security Policy

## Checkpoint Safety
All model checkpoints released alongside `hybrid-ptq` use **`.safetensors` only**—no `.bin` or `.pt` pickle weight files are shipped for inference checkpoints, eliminating arbitrary code execution during weight loading.

## Reporting a Vulnerability
If you find a security issue in `hybrid-ptq` (such as unsafe path handling, command injection, or unintended secret exposure), please report it privately via [GitHub Security Advisories](https://github.com/sxmeero/hybrid-ptq/security/advisories/new) rather than opening a public issue.
