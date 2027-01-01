# Phase 4B Checkpoint Report - Qwen4-35B-A3B EXL3 2.5 bpw (L4 stock v1.7.6)

> **Note (Sanitized Historical Run Log):** Preserved from the Phase 4B verification run. Throughout this log, `OnQ` / `+OnQ` refers to `hybrid-ptq`'s frozen-trellis **`OnQ-Scale`** recovery stage (distinct from on-policy QAT OnQ in `arXiv:2610.29378`; see root `README.md`). Note also that `embed_tokens` (`-eb 16`) is stored in **BF16** (`torch.bfloat16`), confirmed in safetensors and `quantization_config.json`.

## Final status
- Branch: `round2-fwht-3bit` (no push/merge).
- Final model: **`EXL3 Qwen4-35B-A3B 2.5 P1 +OnQ`** (step80, alpha=0.75, frozen routed experts), stock ExLlamaV3 `v1.7.6` `mul1`, BF16 source, 8-bit PLE n-gram sidecar, host BF16 embed (`-eb 16`), `lm_head` 6.0 bits, MTP 5.0 bits, vision 6.0 bits.
- Final resident VRAM: **11.7977 GB** (DP cap 11.8 GB / target <=12.0 GB), `custom_keys=[]`, `recurrent_dtype=torch.float32`, **30 FP32 GDN layers**, forward smoke OK (top1 279).
- OnQ gate: **passed** at step80 alpha=0.75 (`mean_rel_drop=+0.75%`, p99.9 5.2434→5.0707 (−3.29%), max 11.5427→10.8052, top1 0.88018→0.88134); all gate checks passed (`domain_ok=true`, `all_domains_dropped=false` allowed). Exported and verified (`custom_keys=[]`, 30 recurrent layers FP32, forward OK).
- VM: `hybrid-ptq-l4` verified **`TERMINATED`** at 2026-12-31 23:27:59 UTC (after GCS backup); persistent disk retains Stage 1, OnQ, and work dirs.

## Architecture, allocation, and clean Hessian conversion
- DP: `alloc_qwen4_p1.json` / `recipe_qwen4_p1.yaml`; budget 11.8 GB, predicted 11.7977 GB; avg trunk bits 2.5004; histogram `{2.0:517, 2.5:30069, 3.0:244, 4.0:142, 6.0:11}`; roles: QSA indexer 6.0, shared experts 4.0, PLE projections 4.0, `attn_kv` 4.0, head 6.0; 30,982 trunk recipe entries (three fused expert tensors expanded to 30,720 expert linears + shared/PLE/etc).
- Stock groups (Stage 1 and OnQ): text trunk 11.4158 GB (34.02B params), lm_head 0.3819 GB, MTP 0.5588 GB, vision 0.5595 GB, host embed 1.0171 GB, PLE n-gram sidecar **20.8005 GB excluded** from resident/trunk BPW; all files 34.7336 GB. `bpw_nonembed_excl_mtp=2.7334`, `bpw_text_excl_mtp=2.9260`, `bpw_all_host_embed_zero=2.6937`.
- Clean Hessian capture: `--cal-rows 64 --cal-cols 2048` = 131,072 tokens from ExLlamaV3 default calibration corpus (disjoint from held-out `wt2_eval.txt`/`code_eval.txt`); 42 Hessian module files (40 blocks + PLE + lm_head), 31,983 linear keys; loader count propagated from capture; block-packed 64x64 Hessian layout (`_unpack`) fixed and regression-tested; cache hits 20,581 / 31,925 calls; conversion 8,598.9 s.
- Stock audit on both Stage 1 and OnQ: 5 shards, 128,810 tensors, zero custom keys, FP32 GDN state on 30 layers, forward OK.

## Full matched eval (L4; 3,580-token prompt + 512-token generation for speed)
| metric | Stage 1 | +OnQ (step80 alpha 0.75) | delta |
|---|---|---|---|
| WT2 PPL16 | 6.5079 | **6.4189** | −1.37% |
| Code PPL16 | 2.3008 | **2.2953** | −0.24% |
| micro20 | 17/20 | **18/20** | +1 |
| cap50 | 39/50 (gsm 23, py 16) | **40/50** (gsm 24, py 16) | +1 |
| cap50_sec | 193.3 s | 195.4 s | +2.1 s |
| cap50 untruncated out_tokens min/mean/max | 2/50.0/183 | 2/53.2/195 | — |
| cap50 untruncated out_chars min/mean/max | 1/113.1/479 | 1/123.0/499 | — |
| held-out KLD mean (16 docs, 7,152 rows) | 0.145020 | 0.145050 | +0.02% (flat) |
| held-out KLD median / p99 / p99.9 / max | 0.03163 / 1.5823 / 4.4923 / 6.4224 | 0.03178 / 1.6367 / **4.3261** / 7.2287 | p99.9 −3.70% |
| held-out top1 agreement | 0.86829 | 0.86857 | +0.03 pp |
| held-out candidate/ref PPL ratio | 1.0119 | 1.0036 | improved |
| decode tok/s kv8 / kv4 / kvfp16 (ngram RAM) | 18.57 / 17.24 / 15.47 | 16.68 / 16.02 / 16.34 | measured |
| cold prefill tok/s kv8 / kv4 / kvfp16 (ngram RAM) | 503.5 / 694.5 / 961.9 | 1264.8 / 1362.9 / 1373.7 | measured |
| decode tok/s kv8 / kv4 / kvfp16 (ngram disk) | 16.08 / 16.28 / 16.22 | 16.12 / 16.16 / 16.31 | measured |
| cold prefill tok/s kv8 / kv4 / kvfp16 (ngram disk) | 1366.6 / 1354.5 / 1344.7 | 1337.5 / 1364.2 / 1329.5 | measured |

Note: held-out KLD uses unquantized ExLlamaV3 FP16 trunk hidden states + lm_head on 16 eval_data slices (512 tokens each, score_from 64), disjoint from calibration; gate held-out used the 25-seg teacher-target eval set (44,870 tokens capped at 30,370 tokens; 24,329 masked positions). The held-out KLD mean is flat while WT2/Code/micro/cap50 and p99.9 improve; gate held-out domain means: agentic 0.12895→0.12457, chat_multi 0.24192→0.24290 (+0.41%, within 2% tolerance), code 0.09212→0.09097, math 0.10265→0.10140, prose 0.10744→0.10741. RAM/disk speed numbers are reported as measured; RAM prefill was slower in the Stage 1 run and faster in the OnQ run.

## OnQ parity and probe
- Mandatory forward parity vs stock ExLlamaV3 Stage 1 (256 tokens, same EXL3 weights):
  - unfrozen probe: `top1=0.9844`, `max_abs=3.1709`, `mean_abs=0.15764`, `top1_logp_mae=0.01620`, passed.
  - frozen probe: `top1=0.9844`, `max_abs=3.2700`, `mean_abs=0.15927`, `top1_logp_mae=0.01603`, passed.
  - full run parity: `top1=0.9844`, `max_abs=3.2295`, `mean_abs=0.15721`, `frac>2=1.59e-5`, `top1_logp_mae=0.01702`, passed.
- 2-step probe: unfrozen step 236.3/230.9 s, peak 19.67 GB; frozen step 146.3/146.7 s, peak 18.82 GB. Decision: **`FREEZE_ROUTED_EXPERTS=1`** (unfrozen >120 s/step). Trainable: 1,489,664 `svh`/`suh_mult` params + 699,648 norm params; 30,720 routed expert linears frozen; dense trunk, shared experts, PLE projections, lm_head and all norms tuned.
- Full run: 80 steps, grad_accum 2, seq_cap 2048, lr_svh 2.5e-4, lr_norm 2.5e-5, warmup 0.08, clip 0.5, peak allocated 18.82 GB, total stats sec 13,903.3 s (training 12,236.7 s); step 80 task loss 0.1887 / KL 0.0827. Step80 alpha=1.0 narrowly failed (`0.13230` mean vs before `0.13189`, p99.9 improved); alpha=0.75 passed and was selected/exported. Step48 mid-eval: mean 0.13117, p99.9 4.8534, top1 0.8817.

## P1b + OnQ control (Phase 4A)
- P1b + OnQ gate passed step80 alpha=0.75: held-out mean 0.09545→0.09454 (−0.96%), p99.9 5.4978→5.5096 (+0.22%), top1 0.9083→0.9101.
- Public KLD256 0.06643→0.06573; KLD574 0.07224→0.07022 (−2.79%), p99.9 3.7895→3.7080, top1 0.90068→0.90391.
- WT2 6.1014→6.1330, Code 2.2674→2.2706, micro 14/20, cap50 43/50, cap50_sec 292.2, decode 19.62 q8 / 19.88 q4 / 19.99 fp16 tok/s.
- P4v6 + OnQ remains the final 27B release (KLD574 0.06987 vs P1b+OnQ 0.07022; WT2 6.2794 vs 6.1330; micro 16/20 vs 14/20; P1b head5 violates the 6-bit head floor).

## Artifacts and archive
- **Public verification artifacts (`results/`):** `PHASE4B_REPORT.md`, `summary_phase4b.json`, `accounting_qwen4_p1.json`, `accounting_qwen4_p1_onq.json`, `qwen4_p1_full.json`, `qwen4_onq_full.json`, `qwen4_onq_stats.json` (contains `gate.stock_load_verify`), and `recipes/qwen4-35b-a3b-11.80gb.yaml`.
- **Cloud archive (verified):** Stage 1 checkpoint (22 objects, **34,833,798,598 bytes** incl. 20.8 GB PLE sidecar), Stage 2 `OnQ-Scale` checkpoint (23 objects, **34,833,423,973 bytes**), and recovery artifacts (20 objects, **1,040,575,462 bytes**) archived privately prior to Hugging Face publication.

## Spend and shutdown
- VM initial start 2026-12-31 11:30:43 UTC; auto-poweroff 23:17:48 UTC (11h47m05s); backup restart 23:19:36→23:27:59 UTC (8m23s); total **11.924 h**.
- Estimated Phase 4B spend: compute 11.924 h × $1.328/h = **$15.84**; pd-balanced disk 360 GB ≈ **$0.59**; total **~$16.42** (under the $30 hard cap; GCS storage negligible).
- VM verified `TERMINATED`.
