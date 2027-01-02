# Adding a New Model Family

Adding support for a new architecture (such as `Nemotron-3.5-Bolt-74B-A9B`, Llama-4, Gemma-4, or DeepSeek-MoE) requires **two files and zero core rewrites**.

## Step 1: Write `hybrid_ptq/adapters/<arch>.py`

Subclass `FamilyAdapter` from `hybrid_ptq/adapters/base.py` and implement:

1. **Identity & auto-detection (`family`, `prior_filename`, `detect`)**: Set the `family` class attribute (and `prior_filename`) and implement `detect(self, model_dir, config)` so `hybrid-ptq compile` can auto-select your adapter.
2. **Key normalization (`normalize_key`)**: Map Hugging Face safetensors keys (including stacked 3-D MoE expert tensors if applicable) to ExLlamaV3's canonical base key (without `.weight`).
3. **Role classification (`role_of`)**: Map each tensor to a canonical role (`vocab_out`, `attn_kv`, `attn_qo`, `ssm_in`, `ssm_gate`, `ssm_out`, `mlp_up_gate`, `mlp_down`, `moe_expert`, `moe_shared`, `qsa_indexer`, `ple_proj`, `mtp`, `vision`, or non-quantized guard).
4. **Layer extraction & depth (`layer_of`)**: Return the 0-indexed layer number so normalized depth `u = layer / (L - 1)` stays scale-invariant.
5. **Offline geometry helper (`build_<model>_spec`)**: Build a lightweight synthetic `ModelSpec` so CI can validate your adapter and DP VRAM dry-runs on CPU without downloading weights.
6. **Register the adapter** inside `register_builtin_adapters()` in `hybrid_ptq/adapters/base.py` (and re-export if helpful in `hybrid_ptq/adapters/__init__.py`).

## Step 2: Write `hybrid_ptq/priors/<family>.json`

Copy `hybrid_ptq/priors/qwen3_hybrid.json` (dense/hybrid) or `hybrid_ptq/priors/qwen4_moe.json` (sparse MoE) and configure:

- **Byte model:** For MoE models with thousands of routed expert linears, always set `"overhead_mode": "analytic_suh_svh"` and `"include_nonquant_guards": true` (flat per-tensor overhead massively overcounts small routed experts).
- **Mandatory floors:** Keep `head_bits >= 6.0`, `mtp_bits >= 5.0`, `embed_bits = 16.0` (host RAM), routers/norms in FP16, and `A_log`/`dt_bias` + `gdn_recurrent_dtype` in **FP32**.
- **MoE throughput tip:** Stock ExLlamaV3's batched `BC_BlockSparseMLP` fast path requires `K_gate == K_up` on gated MoEs (`exllamav3#502`) and uniform per-layer routed-expert bitrates—group routed expert bitrates homogeneously per layer (`(K_gu, K_down)`) for maximum decode speed.

## Step 3: Validate Locally on CPU

```bash
# Run unit tests + public hygiene checks
pytest -m "not gpu" -v

# Dry-run your prior across consumer VRAM tiers
hybrid-ptq compile --model-dir ./hf_model --adapter <arch> \
  --prior hybrid_ptq/priors/<family>.json \
  --resident-budget-gb 11.8 --out-recipe recipe.yaml --out-json alloc.json
```

## Step 4: Optional Calibration & `OnQ-Scale` on a 24 GB GPU

1. Run `hybrid-ptq calibrate role-swap --pooled` + `calibrate fit-prior` on a small quantized base to replace prior guesses with empirical `delta_kld / (params / 1e8)` sensitivities.
2. Use diverse 2,048-token calibration rows (optionally appending `>= 25%` 4,096-token rows on top rather than halving topic count), unweighted per-expert `H_in` (or upstream `-mae` affinity weighting A/B-tested on `exllamav3 >= 1.8.0`, never naive `g²` router-weighted `H_in`), clean teacher-forced Hessians (never quantized `X_q`), and deterministic CUDA flags (`calibrate lock`).
3. Run a 2-step `OnQ-Scale` probe first to confirm stock-EXL3 forward parity (`top1 >= 0.95`, `top1_logp_mae <= 0.03`) and peak VRAM before launching an 80-step run.
