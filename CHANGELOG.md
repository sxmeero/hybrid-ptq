# Changelog

All notable changes to `hybrid-ptq` are documented in this file. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2027-01-01

### Added
- **Hardware-first Global VRAM DP Compiler (`hybrid_ptq.core.vram_compiler`):** Dynamic programming bit allocator placing `lm_head` (`>= 6-bit` floor) and trunk tensors inside a single resident VRAM budget, supporting both flat and analytic `.suh`/`.svh` per-tensor EXL3 byte accounting plus non-quantized FP16/FP32 guard accounting.
- **Portable Family Adapters & Priors:**
  - `qwen3_hybrid` (`Qwen/Qwen3.8-27B`, 64-layer 3:1 GDN + GQA hybrid, 48 FP32 GDN recurrent layers) — verified at **8.4378 GB** (`7.86 GiB`) resident VRAM (`<= 8.44 GB` cap).
  - `qwen4_moe` (`Qwen/Qwen4-35B-A3B`, 40-layer 3:1 GDN + QSA, 256 routed experts/layer, 8-bit Layer-2 PLE n-gram sidecar excluded from VRAM/DP, 30 FP32 GDN recurrent layers) — verified at **11.7977 GB** (`10.99 GiB`) resident VRAM (`<= 11.80 GB` cap).
- **Deterministic Clean-Hessian Conversion (`convert_exl3.py`, `qwen4_pipeline.py`):** 1-file FIFO streaming Hessian loader and ExLlamaV3 `v1.7.6` `mul1` stock conversion with pinned deterministic CUDA/PyTorch flags, 64x64 block-packed Hessian unpacking, and `-mb 5` MTP floor.
- **Frozen-Trellis `OnQ-Scale` Recovery & Multi-Domain Accept Gate (`onq_trainer.py`, `qwen4_onq.py`, `accept_gate.py`):** Single-24 GB GPU recovery tuning stored FP16 `.suh`/`.svh` per-channel scale vectors and norm weights (`use_reentrant=False`, `lr_svh=2.5e-4`, `grad_clip=0.5`, alpha-blend `{1.0, 0.75, 0.5}` fallback, mandatory stock-EXL3 forward parity check, and `p99.9` + per-domain KLD accept gate).
- **Unified Evaluation & Stock Export Verification (`eval_suite.py`, `export_stock.py`, `fp32_state.py`):** Automated WT2/Code PPL, `micro20`, untruncated `cap50`, held-out KLD, cold-prefill + decode-only speed benchmarks (`ram` and `disk` n-gram modes), and strict stock ExLlamaV3 `v1.7.6` load verification (`custom_keys=[]`, FP32 GDN recurrent state).
- **CPU Test Suite & CI:** 62 CPU unit, contract, and repository-hygiene tests plus automated GitHub Actions CI.
