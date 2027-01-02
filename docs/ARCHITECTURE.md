# Architecture

`hybrid-ptq` separates a **small, stable core** (`hybrid_ptq/core/`) from **declarative model-family drop-ins** (`hybrid_ptq/adapters/` + `hybrid_ptq/priors/`).

## Design Principles

1. **Stock ExLlamaV3 Invariant:** Every converted or recovered checkpoint must load in unmodified upstream ExLlamaV3 (`v1.7.6+`, `mul1` codebook, `custom_keys=[]`).
2. **Hardware-First Budget Enforcement:** The global dynamic programming solver (`core/vram_compiler.py`) accounts for quantized trunk bytes, `lm_head` (`>= 6-bit` floor), stored FP16 `.suh`/`.svh` per-channel scale-vector overhead, non-quantized FP16/FP32 guard tensors, and excluded host-RAM/sidecar components (`embed_tokens`, Qwen4 Layer-2 PLE n-gram sidecar).
3. **Preserving FP32 GDN Recurrent State Semantics:** Hybrid GDN/Mamba recurrent states are preserved in FP32 (`mamba_ssm_dtype = "float32"`); the VRAM compiler budgets static resident weight bytes to leave headroom for dynamic FP32 GDN recurrent state, while attention KV cache is quantized separately (`KV8` / `KV4`).
4. **Single-24 GB GPU Floor:** Conversion streams Hessians through a 1-file FIFO cache (`~1.86 GB` host RSS on 27B), and `OnQ-Scale` recovery freezes all discrete EXL3 trellis codes so Adam state stays ~62 MB (27B) and peak VRAM stays ~18–19 GB.

## Module Layout

| Path | Role |
| --- | --- |
| `hybrid_ptq/cli.py` | Unified CLI (`compile`, `calibrate`, `convert`, `recover`, `export`, `eval`, `inspect-hf`, `build-calib`, `verify-docs`, `qa`) |
| `hybrid_ptq/core/vram_compiler.py` | Global VRAM SuperTensor DP bit allocator + EXL3 YAML recipe generator |
| `hybrid_ptq/core/calibrate.py` | Deterministic lock, 1-file FIFO Hessian loader, quantized-base role swaps, `fit-prior` |
| `hybrid_ptq/core/calib_builder.py` | Disjoint train/selection/lockbox calibration split builder (`build-calib`) |
| `hybrid_ptq/core/preflight.py` | Weightless HF config/tokenizer/safetensors preflight inspector (`inspect-hf`) |
| `hybrid_ptq/core/hout_diag.py` | 24 GB-safe streaming `hout_diag` empirical Fisher capture & schema validator |
| `hybrid_ptq/core/convert_exl3.py` | Deterministic stock ExLlamaV3 `v1.7.6+` conversion wrapper (`--online` / streamed) |
| `hybrid_ptq/core/tbptt_cache.py` | Immutable `SnapshotHybridCache` + HF 5.x `GradientCheckpointingLayer` context manager |
| `hybrid_ptq/core/moe_autograd.py` | Tiled routed-expert EXL3 autograd (`--e-chunk`) & sparse-masked expert AdamW |
| `hybrid_ptq/core/onq_trainer.py` | 24 GB frozen-trellis `OnQ-Scale` recovery (`suh_mult`, `svh`, norms; `use_reentrant=False`) |
| `hybrid_ptq/core/accept_gate.py` | Strict multi-domain gate + Lockbox Cluster-Bootstrap Gate v2 (`--calib-lockbox`) |
| `hybrid_ptq/core/export_stock.py` | Zero-overhead `.suh` fold, accounting report, and stock ExLlamaV3 load verification |
| `hybrid_ptq/core/fp32_state.py` | Enforces and verifies FP32 recurrent state across all GDN layers |
| `hybrid_ptq/core/kld_utils.py` | Chunked logprob scoring and multi-domain / per-document KLD computation |
| `hybrid_ptq/core/eval_suite.py` | Unified eval harness (WT2, Code, `micro20`, untruncated `cap50`, KLD, cold-prefill/decode speed) |
| `hybrid_ptq/core/verify_docs.py` | Automated documentation, version-sync, and manifest consistency verifier (`verify-docs`) |
| `hybrid_ptq/core/qwen4_*.py` | Qwen4-35B-A3B online/precomputed conversion, teacher targets, and routed-expert `OnQ-Scale` v2 |
| `hybrid_ptq/qa/` | Live EXL3 runtime QA verification suite (`hybrid-ptq qa`) |
| `hybrid_ptq/adapters/` | Family adapters (`base.py`, `safetensors_shapes.py`, `qwen3_hybrid.py`, `qwen4_moe.py`) |
| `hybrid_ptq/priors/` | Scale-invariant family prior JSONs (`qwen3_hybrid.json`, `qwen4_moe.json`) |

## Canonical `priors/<family>.json` Schema

Each family prior encodes only scale-invariant parameters (no checkpoint-specific tensor lists):

- `family`, `model`, `version`: Identifier and schema version.
- `allowed_bits`, `allowed_bits_mid`, `allowed_bits_edge`, `allowed_bits_head`, `allowed_bits_trunk_upgrade`: Discrete EXL3 `mul1` bitrate sets.
- `floors`: Mandatory precision floors (`head_bits >= 6.0`, `embed_bits: 16.0`, `mtp_bits >= 5.0`, `vision_bits >= 6.0`, `edge_min_bits`, `role_min_bits`, optional `role_max_bits` / `role_allowed_bits`).
- `role_weights` & `proxy_error_prior`: Empirically calibrated per-role KLD weights and rate-distortion `decay_gamma` (`2.0` → `4^(-Δk)`).
- `byte_model`: Either calibrated flat per-tensor overhead (`qwen3_hybrid`) or exact analytic `.suh`/`.svh` overhead `(in_features + out_features) * 2 + 4` bytes plus non-quantized FP16/FP32 guard accounting (`qwen4_moe`, essential when expanding 30,720 routed experts).
- `fp32_guards` & `runtime`: Declares FP32/FP16 guard tensors (`A_log`, `dt_bias`, norms, routers, hyper-connections), `gdn_recurrent_dtype: "fp32"`, attention-only KV quantization, and optional sidecar exclusions (e.g. Qwen4 8-bit PLE n-gram table).
- `recovery`: Default stabilized `OnQ-Scale` hyperparameters (`lr_svh: 2.5e-4`, `lr_norm: 2.5e-5`, `grad_clip: 0.5`, `alpha_fallback: [1.0, 0.75, 0.5]`, `p99_9_tol: 0.02`, `domain_regression_tol: 0.02`).
