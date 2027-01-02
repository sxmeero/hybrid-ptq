# Security Policy

## Runtime Floor & Upstream CVEs
Always run `hybrid-ptq` checkpoints on **`exllamav3 >= 1.7.6`** (recommended `>= 1.8.0`). This security floor covers the following upstream ExLlamaV3 vulnerabilities:

- **`CVE-2026-84286`:** Loader buffer overflow / indirect kernel dispatch vulnerability in older ExLlamaV3 releases.
- **`CVE-2026-124994`:** Out-of-bounds read (CWE-125, CVSS 6.3) in `ngram_dequant` (`ngram.cu`) via `.head_bias` affecting `exllamav3 <= 1.6.3` (patched in `v1.6.4`).
- **`CVE-2026-124996`:** Out-of-bounds defect in `routing.cu` (patched alongside `CVE-2026-124994` in `v1.6.4`).

## Checkpoint & Loader Safety Defaults
- **`.safetensors`-only inference checkpoints:** All model checkpoints released alongside `hybrid-ptq` ship `.safetensors` weights only—no `.bin` or `.pt` pickle weight files are distributed for inference.
- **`weights_only=True` by default:** Internal PyTorch `.pt` calibration/target loaders use `weights_only=True` to block arbitrary pickle deserialization.
- **`trust_remote_code=False` by default:** Custom Hugging Face tokenizer code (such as `Qwen4-35B-A3B`) is never executed automatically; users must explicitly opt in via `--trust-remote-code` (or `trust_remote_code=True`). Redistributed upstream Qwen4 `.py` tokenizer/processing files are verified byte-identical to upstream `Qwen/Qwen4-35B-A3B`.

## Reporting a Vulnerability
If you find a security issue in `hybrid-ptq` (such as unsafe path handling, command injection, or unintended secret exposure), please report it privately via [GitHub Security Advisories](https://github.com/sxmeero/hybrid-ptq/security/advisories/new) rather than opening a public issue.
