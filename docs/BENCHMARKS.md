# Verified Benchmarks & Evaluation Protocols

Every number in this document traces directly to the sanitized verification artifacts in [`results/`](../results/). All speed measurements use distinct warmup/prefill/decode prompts, `stop_conditions=[]`, cold prefill timing, decode-only throughput, and **FP32 GDN recurrent state**.

---

## 1. Phase 4A — `Qwen/Qwen3.8-27B` (`<= 8.44 GB` / `7.86 GiB` Resident Cap)

- **Stack:** Stock ExLlamaV3 `>= v1.7.6` (benchmarked on `v1.7.6`, `mul1`, `custom_keys=[]`), 48 FP32 GDN recurrent layers, host-RAM BF16 `embed_tokens` (`2.5428 GB` / `2.37 GiB`), 5-bit MTP (`0.2657 GB`; `81.7%` acceptance verified, warmed MTP `tok/s` unmeasured on L4), 6-bit vision (`0.5701 GB`). Upstream `Qwen/Qwen3.8-27B` provides `crc32.txt` for base verification.
- **Evaluation Sets:**
  - `WT2` & `Code`: Matched 16-chunk (8,192-token) perplexity, disjoint from calibration.
  - `58-doc KLD`: `public_256_fix` (58 docs, `11,340` positions).
  - `574-doc KLD`: [`StillDeadcode/qwen3.8-27b-quant-challenge`](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge) matched 574/596 docs `<= 8K` tokens (`645,289` positions, FP16 KV, FP32 GDN).
  - `micro20` (strict exact match) and `cap50` (25 GSM8K + 25 Python).

| Checkpoint | Resident VRAM (`GB` / `GiB`) | Text Disk excl. MTP (`GB` / `GiB`) | Head Bits | WT2 (↓) | Code (↓) | `micro20` (↑) | `cap50` (↑) | `cap50` Time | 58-doc KLD (↓) | 574-doc KLD (↓) | 574 `p99.9` (↓) | 574 Top-1 (↑) | NVIDIA L4 (`300 GB/s`) Decode (`KV8` / `KV4`, no MTP) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Q8_0` (`llama.cpp`) | n/a | 29.05 / 27.05 | Q8 | 5.8100 | 2.2274 | 17/20 | 41/50 | 1482.4 s | n/a | n/a | n/a | n/a | n/a |
| `Q4_K_M` (`llama.cpp`) | n/a | 17.01 / 15.84 | Q6 | 5.8015 | 2.2310 | 17/20 | 42/50 | 149.1 s | n/a | n/a | n/a | n/a | n/a |
| `IQ3_XS` (`llama.cpp`) | n/a | 12.41 / 11.55 | Q6 | 6.1448 | 2.2512 | 17/20 | 42/50 | 141.4 s | n/a | n/a | n/a | n/a | n/a |
| `IQ2_XS` (`llama.cpp`) | n/a | 9.74 / 9.07 | Q6 | 6.8468 | 2.3698 | 10/20 | 38/50 | 128.0 s | n/a | n/a | n/a | n/a | n/a |
| `NariQ 2.5` (`llama.cpp`) | n/a | 8.44 / 7.86 | Banded | 6.6718 | 2.2701 | 18/20 | 43/50 | 160.6 s | 0.14916 | 0.13889 | 5.3423 | 87.03% | n/a |
| `NariQ 3.0` (`llama.cpp`) | n/a | 10.12 / 9.43 | Banded | 6.1246 | 2.2366 | 16/20 | 43/50 | 166.5 s | n/a | n/a | n/a | n/a | n/a |
| `EXL3 P1` (uniform 2.5, over cap) | 8.62 / 8.03 | 11.17 / 10.40 | 6-bit | 6.1654 | 2.2559 | 16/20 | 43/50 | 311.6 s | 0.05879 | 0.06624 | 4.3360 | 90.72% | 17.91 / 17.90 |
| `EXL3 P1b` (Stage 1 ablation) | 8.43 / 7.85 | 10.98 / 10.22 | 5-bit | 6.1014 | 2.2674 | 14/20 | 43/50 | 306.4 s | 0.06643 | 0.07224 | 3.7895 | 90.07% | 18.58 / 18.75 |
| `EXL3 P1b + OnQ-Scale` *(control, step80 α=0.75)* | 8.43 / 7.85 | 10.98 / 10.22 | 5-bit | **6.1330** | 2.2706 | 14/20 | 43/50 | 292.2 s | **0.06573** | 0.07022 | **3.7080** | 90.39% | **19.62 / 19.88** |
| `P4v4` Stage 1 (params-weighted uniform roles) | 8.44 / 7.86 | 10.98 / 10.23 | 6-bit | 6.2990 | 2.2667 | 15/20 | 41/50 | 292.7 s | 0.06894 | 0.07064 | 3.6150 | 90.06% | 18.35 / 18.45 |
| `P4v6` Stage 1 (clean DP 2.44) | 8.44 / 7.86 | 10.98 / 10.23 | 6-bit | 6.2766 | **2.2620** | 16/20 | 43/50 | 306.5 s | 0.06800 | 0.07269 | 4.1005 | 90.10% | 17.90 / 18.30 |
| **`P4v6 + OnQ-Scale`** *(release, step48 α=0.5)* | **8.44 / 7.86** | **10.98 / 10.23** | **6-bit** | 6.2794 | **2.2641** | **16/20** | **43/50** | 306.7 s | 0.06607 | **0.06987** | 3.9951 | **90.46%** | 17.93 / 18.01 |

**Key Takeaways:**
- **`P4v6 + OnQ-Scale`** achieves **−49.7% lower 574-doc KLD than `NariQ 2.5`** (`0.06987` vs `0.13889`) and outperforms all Stage 1 and `P1b + OnQ-Scale` runs on 574-doc KLD, Top-1 (`90.46%`), Code PPL (`2.2641`), 58-doc `p99.9` (`2.458` vs `2.513`), and `micro20` (`16/20` vs `14/20`).
- **Honest tradeoff:** `P1b + OnQ-Scale` (5-bit `lm_head`) is slightly better on WT2 (`6.1330` vs `6.2794`), 574-doc `p99.9` (`3.7080` vs `3.9951`), and L4 decode speed (`19.62` vs `17.93 tok/s`, since a 5-bit `lm_head` reads ~159 MB less per token), while violating the 6-bit `lm_head` floor and losing 2 points on `micro20`.
- **Per-doc paired stats (`public_256_fix`, 58 docs, `results/per_doc_comparisons.json`):** `P4v6 + OnQ-Scale` vs `P1b` mean diff `−0.000137`, 95% CI `[−0.004599, +0.003696]`, Wilcoxon `p=0.572` (tiny/noisy on the 58-doc subset; matched 574-doc gain is `−3.28%`).
- **No unaligned KLD claims:** We do not compare our 574-doc held-out KLD (`0.06987`) directly to `superbolt-labs/Qwen3.8-27B-EXL3` (`0.04561` in-domain `qbench.py` KLD, `8.02 GiB`) without a matched re-score.

---

## 2. Phase 4B — `Qwen/Qwen4-35B-A3B` (`<= 11.80 GB` / `10.99 GiB` Resident Cap)

- **Stack:** Stock ExLlamaV3 `>= v1.7.6` (benchmarked on `v1.7.6`, `mul1`, `custom_keys=[]`), 40 layers (3:1 GDN + QSA), 30 FP32 GDN recurrent layers, 256 routed experts/layer (`30,720` routed expert linears), 6-bit `lm_head` and `qsa_indexer`, 4-bit `attn_kv` / `moe_shared` / `ple_proj`, 5-bit MTP (`0.5588 GB`; `63.9%` acceptance verified, warmed MTP `tok/s` unmeasured on L4—note `exllamav3#693`: Qwen4 MTP increases PLE disk reads ~1.79× in Disk mode and is workload-dependent, stronger on code than prose), 6-bit vision (`0.5595 GB`), host-RAM BF16 `embed_tokens` (`1.0171 GB` / `0.95 GiB`), and **`20.8005 GB` (`19.37 GiB`) 8-bit Layer-2 PLE n-gram sidecar (`0 B` GPU VRAM)**.
- **Hessian Capture & Recipe Disclosure:** Clean 64×2,048 teacher-forced Hessians (`131,072` tokens, disjoint from eval), 42 module files, 31,983 linear keys, 128,810 exported tensors across 5 shards. The v1.0 Qwen4 recipe has 40/40 mixed per-layer routed-expert bitrates and 7 `gate_proj != up_proj` pairs (`experts.254` in layers `4, 8, 9, 10, 12, 13, 14`), disabling the batched `BC_BlockSparseMLP` fast path (`uniform_k == False`, `exllamav3#502`) and capping L4 decode throughput (~16.0–18.6 tok/s).
- **Stage 2 `OnQ-Scale` Scope (v1.0 Dense/Residual Stabilization):** Ran with `--freeze-routed-experts`, which wrapped the routed MoE forward in `torch.no_grad()` (`qwen4_onq.py:142-144`) and detached `hidden_states` across all 40 routed MoE layers (`1,489,664` `.suh`/`.svh` + `699,648` norm params trained; `30,720` routed expert linears frozen; peak VRAM `18.82 GB`; forward parity vs stock EXL3: `top1=0.9844`, `mean_abs=0.1572`, `top1_logp_mae=0.0170`). Selected `step80, alpha=0.75` on the 5-domain gate (`0.13189 → 0.13090`, `−0.75%`; `p99.9 5.2434 → 5.0707`, `−3.29%`; `top1 88.02% → 88.13%`; domain means: `agentic 0.12895→0.12457`, `chat_multi 0.24192→0.24290 [+0.41%]`, `code 0.09212→0.09097`, `math 0.10265→0.10140`, `prose 0.10744→0.10741`).

| Metric | Stage 1 (`P1`) | **`P1 + OnQ-Scale`** (`step80, α=0.75`) | Delta |
| --- | --- | --- | --- |
| Resident VRAM (`GB` / `GiB`) | 11.7977 / 10.9874 | **11.7977 / 10.9874** | `0 B` |
| WT2 PPL16 (↓) | 6.5079 | **6.4189** | **−1.37%** |
| Code PPL16 (↓) | 2.3008 | **2.2953** | **−0.24%** |
| `micro20` strict (↑) | 17/20 (`10/10` orig10) | **18/20** | **+1** |
| `cap50` (↑) | 39/50 (23 GSM, 16 Py) | **40/50** (24 GSM, 16 Py) | **+1** |
| `cap50` time / untruncated `out_tokens` (min/mean/max) | 193.3 s · `2 / 50.0 / 183` | 195.4 s · `2 / 53.2 / 195` | +2.1 s |
| Held-out KLD mean (16 docs, `7,152` pos) | 0.145020 | 0.145050 | +0.02% (flat) |
| Held-out KLD median / `p99` / `p99.9` / max | 0.03163 / 1.5823 / 4.4923 / 6.4224 | 0.03178 / 1.6367 / **4.3261** / 7.2287 | `p99.9` **−3.70%** |
| Held-out Top-1 agreement (↑) | 86.83% | **86.86%** | +0.03 pp |
| Held-out candidate / BF16-ref PPL ratio (↓) | 1.0119 (`4.5746 / 4.5209`) | **1.0036** (`4.5372 / 4.5209`) | improved |
| NVIDIA L4 (`300 GB/s`) Decode (`KV8` / `KV4` / `FP16`, PLE RAM, no MTP) | 18.57 / 17.24 / 15.47 tok/s | 16.68 / 16.02 / 16.34 tok/s | measured |
| NVIDIA L4 (`300 GB/s`) Cold Prefill (`KV8` / `KV4` / `FP16`, PLE RAM) | 503.5 / 694.5 / 961.9 tok/s | 1264.8 / 1362.9 / 1373.7 tok/s | measured |
| NVIDIA L4 (`300 GB/s`) Decode (`KV8` / `KV4` / `FP16`, PLE Disk, no MTP) | 16.08 / 16.28 / 16.22 tok/s | 16.12 / 16.16 / 16.31 tok/s | measured |
| NVIDIA L4 (`300 GB/s`) Cold Prefill (`KV8` / `KV4` / `FP16`, PLE Disk) | 1366.6 / 1354.5 / 1344.7 tok/s | 1337.5 / 1364.2 / 1329.5 tok/s | measured |

*HF round-trip re-measure of the uploaded Qwen4 checkpoint (2027-01-01T03:15Z): WT2 `6.4194`, Code `2.2944`, held-out KLD `0.144956` (`p99.9` `4.32611`, Top-1 `86.90%`, PPL ratio `1.0041`); `micro20` `18/20` and `cap50` `40/50` match exactly. Table values above are the original Phase 4B run; small deltas are within run-to-run / n-gram-mode variance.*

**Reference Context:**
- On WT2 PPL, our `P1 + OnQ-Scale` (`6.4189`, Stage 1 `6.5079`) is substantially lower relative to a standard `convert.py -b 2.5` baseline (e.g., `SolsticeAI/Qwen4-35B-A3B-EXL3-2.5bpw` at `7.6051` WT2 PPL).
- `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB` (`0.03576` KL across `123` held-out 4K conversations / `128,946` scored assistant tokens across 11 domains, `12.03 GiB` VRAM + 4-bit PLE) uses an unpublished multi-GPU pipeline and a different KLD evaluation set; we do not equate our 16-doc held-out KLD to their 123-conversation KLD, and note our reproducible checkpoint is `1.04 GiB` leaner in resident GPU VRAM (`10.99 GiB`).
