# Phase 4A Checkpoint Report — Qwen3.8-27B EXL3 2.5 bpw

> **Note (Sanitized Historical Run Log):** Preserved from the Phase 4A verification run. Throughout this log, `OnQ` / `+OnQ` refers to `hybrid-ptq`'s frozen-trellis **`OnQ-Scale`** recovery stage (distinct from on-policy QAT OnQ in `arXiv:2610.29378`; see root `README.md`). The CPU test suite recorded below (`44 passed`) expanded to `62 passed` in v1.0.0.

## Final status

- Branch: `round2-fwht-3bit` (commit at closeout, no push/merge).
- Final model: `EXL3 27B 2.5 P4v6 +OnQ` (step48, alpha=0.5), stock mul1 EXL3 safetensors, zero custom CUDA kernels.
- Resident VRAM: **8.4378 GB** (cap 8.44 GB), host BF16 embed (`-eb 16`), `lm_head` 6.0 bits in global DP (`-hb 6`), MTP 5 bits (`-mb 5`).
- FP32 GDN recurrent state verified on 48 layers in export/eval; attention KV quantized only (q8/q4 tested).
- Stock verify: `custom_keys=[]`, `recurrent_dtype=torch.float32`, `forward_ok=true`.
- Local tests: **44 passed, 1 warning, exit 0** (`python -m pytest -v hybrid_ptq/tests`, clean `.pytest_cache`).
- VM: `hybrid-ptq-l4` **TERMINATED**; disk 360 GB retained intact; GCS backup complete.
- Estimated Phase 4A spend: **~$21–22** (VM runtime ~15 h 10 m at ~$1.33/h g2-standard-16 asia-east1 + ~$0.9 extra pd-balanced disk; GCS archive negligible). Cap was raised to $28; actual stayed under $25.

## Final comparison table

| model | file_gb | resident_gb | trunk_bpw | wt2 | code | micro | cap50 | cap50_sec | speed_tok_s_kv8 | speed_tok_s_kv4 | kld_256_mean | kld_574_mean | kld_574_p99_9 | kld_574_top1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Q8_0 (llama.cpp) | 29.0471 | n/a | n/a | 5.81000 | 2.22740 | 17/20 | 41/50 (gsm 23, py 18) | 1482.4 | n/a | n/a | n/a | n/a | n/a | n/a |
| Q4_K_M (llama.cpp) | 17.0054 | n/a | n/a | 5.80150 | 2.23100 | 17/20 | 42/50 (gsm 24, py 18) | 149.1 | n/a | n/a | n/a | n/a | n/a | n/a |
| IQ3_XS (llama.cpp) | 12.4067 | n/a | n/a | 6.14480 | 2.25120 | 17/20 | 42/50 (gsm 23, py 19) | 141.4 | n/a | n/a | n/a | n/a | n/a | n/a |
| IQ2_XS (llama.cpp) | 9.7425 | n/a | n/a | 6.84680 | 2.36980 | 10/20 | 38/50 (gsm 23, py 15) | 128.0 | n/a | n/a | n/a | n/a | n/a | n/a |
| NariQ 2.5 (llama.cpp) | 8.4430 | n/a | n/a | 6.67180 | 2.27010 | 18/20 | 43/50 (gsm 24, py 19) | 160.6 | n/a | n/a | 0.14916 | 0.13889 | 5.34231 | 0.87034 |
| NariQ 3.0 (llama.cpp) | 10.1240 | n/a | n/a | 6.12460 | 2.23660 | 16/20 | 43/50 (gsm 24, py 19) | 166.5 | n/a | n/a | n/a | n/a | n/a | n/a |
| EXL3 27B 2.5 P1 (uniform 2.5, head6) | 11.1651 | 8.6223 | 2.6919 | 6.16540 | 2.25590 | 16/20 | 43/50 (gsm 24, py 19) | 311.6 | 17.9100 | 17.9000 | 0.05879 | 0.06624 | 4.33605 | 0.90719 |
| EXL3 27B 2.5 P1b ablation (head5) | 10.9751 | 8.4323 | 2.6325 | 6.10140 | 2.26740 | 14/20 | 43/50 (gsm 24, py 19) | 306.4 | 18.5800 | 18.7500 | 0.06643 | 0.07224 | 3.78951 | 0.90068 |
| EXL3 27B 2.5 P1b +OnQ (step80, alpha=0.75) | 10.9751 | 8.4323 | 2.6325 | 6.13300 | 2.27060 | 14/20 | 43/50 (gsm 24, py 19) | 292.2 | 19.6200 | 19.8800 | 0.06573 | 0.07022 | 3.70800 | 0.90391 |
| P4 Stage1 v2 (probe-compounding) | 10.9793 | 8.4365 | 2.6339 | 6.25000 | 2.28370 | 16/20 | 42/50 (gsm 24, py 18) | 313.0 | 18.8400 | 19.2300 | 0.08166 | 0.08596 | 4.40054 | 0.89163 |
| P4 Stage1 v3 (family-calibrated) | 10.9790 | 8.4362 | 2.6338 | 6.10990 | 2.27020 | 15/20 | 43/50 (gsm 24, py 19) | 280.8 | 18.9500 | 19.0400 | 0.07052 | 0.07689 | 4.21287 | 0.89886 |
| P4 Stage1 v4 (params-weighted uniform roles) | 10.9796 | 8.4368 | 2.6340 | 6.29900 | 2.26670 | 15/20 | 41/50 (gsm 23, py 18) | 292.7 | 18.3500 | 18.4500 | 0.06894 | 0.07064 | 3.61498 | 0.90057 |
| P4 Stage1 v5 (delta/proxy_sum roles; rejected) | 10.9806 | 8.4378 | 2.6343 | 6.32530 | 2.27910 | 16/20 | 42/50 (gsm 24, py 18) | 285.1 | 17.9700 | 18.4800 | 0.07975 | 0.08485 | 4.36945 | 0.89153 |
| EXL3 27B 2.5 P4v6 Stage 1 (clean DP 2.44, head6) | 10.9806 | 8.4378 | 2.6343 | 6.27660 | 2.26200 | 16/20 | 43/50 (gsm 24, py 19) | 306.5 | 17.9000 | 18.3000 | 0.06800 | 0.07269 | 4.10049 | 0.90103 |
| **EXL3 27B 2.5 P4v6 +OnQ (step48, alpha=0.5)** | **10.9806** | **8.4378** | **2.6343** | **6.27940** | **2.26410** | **16/20** | **43/50 (gsm 24, py 19)** | **306.7** | **17.9300** | **18.0100** | **0.06607** | **0.06987** | **3.99514** | **0.90457** |

## Stage 1 → Stage 2 OnQ delta

- Held-out gate (calib eval 109 segs / 135,500 tok): pooled mean 0.09724 → 0.09588 (−1.39%), p99.9 5.5628 → 5.5896 (+0.48%), top1 0.9062 → 0.9091 (+0.28 pp); gate passed at **step48, alpha=0.5** with `domain_regression_tol=0.02`, `require_all_domains_drop=false`.
- Public 256-fix KLD (58 docs / 11,340 positions): **0.06800 → 0.06607** (−2.84%).
- Matched 574-doc ≤8K KLD (645,289 positions): **0.07269 → 0.06987** (−3.88%; beats P1b 0.07224 by 3.28%, beats NariQ 2.5 0.13889 by 49.7%).
- KLD-574 top1 agreement: 0.90103 → 0.90457; p99.9: 4.10049 → 3.99514.
- WT2 6.2766 → 6.2794; Code 2.2620 → 2.2641; micro 16/20 → 16/20; cap50 43/50 → 43/50; decode 17.93 q8 / 18.01 q4 / 18.12 fp16 tok/s with FP32 GDN state.
- `cap50_sec` is flat at **306.4–306.7s** across the matched `P1b`, `P4v6 Stage 1`, and `P4v6 +OnQ` runs (all 43/50); the earlier ablations vary 280.8–313.0s. Phase 4A stored only a 200-char `got` preview, so output lengths were truncated and no output-length comparison is valid; `eval_suite.py` now records untruncated `out_chars` and `out_tokens` for Phase 4B.

## Per-document statistics (public_256_fix, 58 docs, 11,340 positions)

Per-doc mean KLD computed via a 22–24 s pass per model (`per_doc_comparisons.json`; 5000 bootstrap resamples, seed 1234; Wilcoxon one-sided less):

- **P4v6 vs P1b**: mean diff +0.001708, 95% CI [−0.002606, +0.005686], win rate 41.4%, Wilcoxon p=0.881 (not significant; Stage 1 slightly worse).
- **P4v6+OnQ vs P1b**: mean diff −0.000137, 95% CI [−0.004599, +0.003696], win rate 50.0%, Wilcoxon p=0.572 (tiny/noisy 256-fix per-doc advantage; matched 574-doc gain is larger at −3.28%).
- **NariQ 2.5**: no per-doc public_256_fix scores cached (existing `.rows` covers the 596-doc public set, not the 58-doc subset); aggregate KLD 0.13889 reported.

## Bugs and fixes per progression point

- **P1**: uniform 2.5 trunk + head6 gives KLD574 0.06624 but resident 8.6223 GB > 8.44 GB cap; baseline only.
- **P1b**: head5 ablation fits cap (8.4323 GB) and KLD574 0.07224 but violates the 6-bit lm_head floor.
- **v2**: probe-compounding DP over-concentrated 2.0-bit cells (KLD574 0.08596); replaced by additive calibrated objective.
- **v3**: unweighted family calibration over-funded tiny KV tensors at 4–6 bpw and starved large MLP (KLD574 0.07689); also exposed invalid pre-fix speed eval (143 tok/s) and a prior metadata copy bug (v3 wt2/code wrongly copied from v4; cleared and re-measured).
- **v4**: params-weighted uniform role weights cut attn_kv/ssm_gate cells (KLD574 0.07064; best Stage 1 matched574, beating v6 Stage 1 0.07269, but still worse than final v6 +OnQ 0.06987).
- **v5**: `delta_kld / proxy_sum` role weights + family calibration double-normalized small raw proxy sums (ssm_gate 3.0, 122 2.0-bit cells; KLD574 0.08485). Fixed permanently in `calibrate.py`: fit `delta_kld/(params/1e8)` when `family_calibration=True` and `params_weight_power=1.0`; added `calibrate fit-prior`; regenerated prior from `p4_role_probe_pooled.json` (attn_kv 8.0, ssm_gate 2.696, ssm_out 2.297, attn_qo 1.0, mlp_up_gate 0.448, mlp_down 0.311, ssm_in 0.111).
- **v6**: symmetric `decay_gamma=2.0` overvalued 3.5–5.0 bpw upgrades; trunk capped to {2.0,2.5} mid and {2.5} edge with `role_min_bits` floors (attn_kv/attn_qo/ssm_gate/ssm_out ≥2.5), producing 50 2.0-bit cells on ssm_in/mlp_down/mlp_up_gate and resident 8.4378 GB. Stage 1 KLD574 0.07269 is worse than v4 Stage 1 0.07064 and slightly worse than P1b 0.07224; v6 +OnQ lowers it to 0.06987, the best matched-574 result.
- **P1b +OnQ control**: identical stabilized Stage 2 run on the P1b (head5) ablation; gate passed at step80 alpha=0.75 (held-out mean 0.09545→0.09454, −0.96%; p99.9 5.4978→5.5096, +0.22%; top1 0.9083→0.9101, +0.18 pp). Public 256-fix KLD 0.06643→0.06573; matched 574-doc KLD 0.07224→0.07022 (−2.79%), p99.9 3.7895→3.7080, top1 0.90068→0.90391; WT2 6.1014→6.1330, Code 2.2674→2.2706, micro 14/20, cap50 43/50, cap50_sec 292.2, decode 19.62 q8 / 19.88 q4 tok/s. P1b+OnQ beats Stage 1 P4v6 on KLD574 (0.07022 vs 0.07269) but remains behind final P4v6+OnQ (0.06987, −0.5%) and P1b's head5 violates the 6-bit lm_head floor; P4v6+OnQ keeps the best matched KLD574 and top1.
- **v6 +OnQ**: gate passed step48 alpha=0.5; export initially failed ENOSPC on full disk (disk resized 260→360 GB; recovered export from `trained_params_selected.pt`; `onq_trainer` now catches export exceptions and never deletes pre-existing out_dir, fails fast on existing out_dir). `eval_speed` fixed: warmup, distinct prompts, `stop_conditions=[]`, cold prefill timing, actual token count, decode-only speed (~18 tok/s L4). `fp32_state` now passes `CacheLayer_quant` class; `onq_trainer` gate defaults read from prior, step-48 fallback uses checkpoints from current run, stats circular-reference fixed; `summarize_phase4.py` cap50 total_pass bug fixed, pre-fix speeds filtered, truncated cap50 output-length comparison removed (reports flat `cap50_sec` instead), untruncated `out_chars`/`out_tokens` added to `eval_suite.py` cap50; `kld_utils` now emits per-doc scores; public hygiene paths/emails removed from `hybrid_ptq/`.

## Artifacts and archive

- **Public verification artifacts (`results/`):** `PHASE4A_REPORT.md`, `summary_phase4.json`, `accounting_27b_p4v6_onq.json`, `results_phase4_p4v6_onq_full.json`, `onq_stats_27b_p4v6.json`, `p1b_onq_full.json`, `per_doc_comparisons.json`, and `recipes/qwen3.8-27b-8.44gb.yaml`.
- **Cloud archive (verified):** Final `P4v6 + OnQ-Scale` checkpoint (17 files / 11,840,759,747 bytes, matching `accounting_27b_p4v6_onq.json`) and full training/eval artifacts archived privately prior to Hugging Face publication.
