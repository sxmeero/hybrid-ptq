# hybrid-ptq

[![CI](https://github.com/sxmeero/hybrid-ptq/actions/workflows/ci.yml/badge.svg)](https://github.com/sxmeero/hybrid-ptq/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![ExLlamaV3 >= 1.7.6](https://img.shields.io/badge/ExLlamaV3-%3E%3D1.7.6%20stock-green.svg)](https://github.com/turboderp-org/exllamav3)
[![Hugging Face Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/sxmeero)

Budget-exact EXL3 quantization for dense, hybrid GDN, and MoE LLMs on a single 24 GB GPU — **100% stock ExLlamaV3 safetensors, zero engine forks**. `hybrid-ptq` pairs hardware-first dynamic programming bit allocation with frozen-trellis **`OnQ-Scale`** KL scale recovery, letting 27B–35B models run locally without custom runtimes, modified kernels, or multi-GPU clusters.

> **Status & Compatibility:** Active MIT-licensed engine (`v1.0.3`; security floor `exllamav3 >= 1.7.6`, recommended `>= 1.8.0`). Reference checkpoints load directly in stock **ExLlamaV3** and **TabbyAPI** (`Qwen3.8-27B` also loads in **`trellis-serve`** and **vLLM XPU**; `Qwen4-35B-A3B` requires stock ExLlamaV3 `>= 1.7.6` or TabbyAPI).

---

## Verified v1.0 Reference Checkpoints (100% Stock ExLlamaV3 `>= v1.7.6` `mul1`)

![hybrid-ptq v1.0 Verified Stock ExLlamaV3 Benchmarks](docs/assets/benchmarks.png)

Both reference checkpoints load in unmodified upstream ExLlamaV3 (`>= v1.7.6`, recommended `>= v1.8.0`, `custom_keys=[]`), preserve upstream FP32 GDN recurrent state semantics, and are licensed under **Apache-2.0** (matching their upstream Qwen base models).

| Model (Checkpoint) | Target GPU | Resident GPU VRAM (`GB` / `GiB`) | Host-RAM & Sidecar Footprint | Key Quality Metrics | NVIDIA L4 (`300 GB/s`) Decode (`KV8` / `KV4`, FP32 GDN, no MTP) | 5-bit MTP Acceptance *(tok/s unmeasured)* | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.8-27B** (`P4v6 + OnQ-Scale`, `step48, α=0.5`) | 12 GB+ | **8.44 GB** (`7.86 GiB`) *(actual `8.4378 GB`)* | `2.54 GB` (`2.37 GiB`) BF16 embed in host RAM · `0.27 GB` 5-bit MTP · `0.57 GB` 6-bit vision (`11.82 GB` safetensors; `11.84 GB` full repo) | [574/596 `<=8K` StillDeadcode](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge) KLD **0.06987** (−3.88% vs Stage 1; −49.7% vs NariQ 2.5; Top-1 **90.46%**, p99.9 `3.995`) · WT2 `6.2794` · Code `2.2641` · `micro20` **16/20** · `cap50` **43/50** | `17.93` / `18.01` tok/s *(cold prefill `~1,080` tok/s)* | `81.7%` verified | [🤗 Apache-2.0](https://huggingface.co/sxmeero/Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale) |
| **Qwen4-35B-A3B** (`P1 + OnQ-Scale`, `step80, α=0.75`, dense/residual stabilization) | 16 GB+ | **11.80 GB** (`10.99 GiB`) *(actual `11.7977 GB`)* | `1.02 GB` (`0.95 GiB`) BF16 embed in host RAM · **`20.80 GB` (`19.37 GiB`) 8-bit PLE n-gram sidecar (`0 B` GPU VRAM; NVMe SSD `3.34 GiB` host RAM or RAM `22.70 GiB`)** · `0.56 GB` MTP · `0.56 GB` vision (`34.73 GB` safetensors; `34.83 GB` full repo) | WT2 **6.4189** (−1.37%) · Code **2.2953** · `micro20` **18/20** · `cap50` **40/50** · 16-doc held-out KLD `0.14505` (flat mean; p99.9 **4.3261** −3.70%, Top-1 **86.86%**, PPL ratio **1.0036**) | RAM: `16.68` / `16.02` tok/s · Disk: `16.12` / `16.16` tok/s *(cold prefill `~1,338–1,364` tok/s)* | `63.9%` verified *(see `#693` caveat)* | [🤗 Apache-2.0](https://huggingface.co/sxmeero/Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale) |

*GPU & runtime notes (verified on NVIDIA L4, `300 GB/s`): `Qwen3.8-27B` fits comfortably on 12 GB cards (`9.29–9.72 GiB` peak `nvidia-smi` at 8K–32K `KV4`/`KV8`, `2.28–2.71 GiB` free; upstream `Qwen/Qwen3.8-27B` ships `crc32.txt` for base verification). `Qwen4-35B-A3B` loads at `11.54–11.57 GiB` idle (`10.99 GiB` resident weights) and peaks at `12.20–12.24 GiB` `nvidia-smi` at 8K `KV4`/`KV8` (`16K/32K KV4` peaks `12.26–12.40 GiB`; `4-way batch` peak `12.61 GiB` — overflows a 12 GiB card at 8K full-GPU; **16 GB+ GPU recommended**), while NVMe disk streaming (`EXL3_NGRAM_STREAM=1`) peaks at just `3.34 GiB` host RAM vs `22.70 GiB` in RAM mode (`=0`). Warmed 5-bit MTP `tok/s` has not yet been measured on L4; on Qwen4, built-in MTP raises PLE disk reads (~1.79× under `EXL3_NGRAM_STREAM=1`) and is workload-dependent—stronger on code than prose (`exllamav3#693`).*

---

## Why `hybrid-ptq`?

Existing low-bit workflows typically trade off one of three constraints: requiring full unquantized BF16 VRAM for sensitivity sweeps, relying on custom container formats and forked runtimes, or needing multi-GPU or unpublished QAD pipelines. `hybrid-ptq` is an MIT-licensed toolkit that complements upstream ExLlamaV3 to close that gap on a **single 24 GB GPU**:

- **100% stock ExLlamaV3 `>= v1.7.6` (`mul1`, recommended `>= v1.8.0`):** Zero custom CUDA kernels, zero engine forks, zero non-standard containers—runs out of the box in ExLlamaV3 and TabbyAPI (`Qwen3.8-27B` also works in `trellis-serve` and vLLM XPU). Minimum security floor `>= v1.7.6` covers `CVE-2026-84286`, `CVE-2026-124994`, and `CVE-2026-124996` (see [SECURITY.md](SECURITY.md)).
- **Hardware-first global VRAM DP compiler:** Places `lm_head` (`>= 6-bit` floor) and all trunk tensors inside a single exact resident byte budget (`--resident-budget-gb`), with analytic stored FP16 `.suh`/`.svh` per-channel scale-vector overhead, non-quantized FP16/FP32 guard accounting, and declarative per-family JSON priors (`hybrid_ptq/priors/`).
- **Frozen-trellis `OnQ-Scale` recovery with strict multi-domain gating:** Keeps discrete EXL3 trellis codes frozen and tunes only stored FP16 `.suh`/`.svh` per-channel scale vectors and RMSNorm/GatedRMSNorm weights in ~18–19 GB VRAM (`+0 B` checkpoint overhead)—cutting dense/GDN `Qwen3.8-27B` 574-doc KLD by `−3.88%` (`0.07269 → 0.06987`; `−49.7%` vs `NariQ 2.5`), while v1.0 sparse MoE (`Qwen4-35B-A3B`, `--freeze-routed-experts`) acted as dense/residual-path tail-spike (`p99.9 −3.70%`) and PPL stabilization (full routed-expert MoE autograd recovery is planned for `v1.1.0`). Protected by a mandatory stock-EXL3 forward parity check and multi-domain / `p99.9` tail-KLD accept gate with `{1.0, 0.75, 0.5}` alpha-blend fallback.
- **FP32 GDN recurrent state preserved by default:** Preserves upstream FP32 GDN recurrent state semantics (`mamba_ssm_dtype = "float32"`), while the VRAM compiler budgets static resident weight bytes to leave headroom for dynamic FP32 GDN recurrent state (~151 MB on 27B; 30 layers on Qwen4) and quantizes only the attention KV cache (`KV8` / `KV4`).

### Terminology & Prior Art (`OnQ-Scale`)

We name our Stage 2 recovery method **`OnQ-Scale`** to distinguish it clearly from **OnQ** (*"Right On Q"*, Zheng et al., Oct 2026, `arXiv:2610.29378`), which performs on-policy QAT updating both weights and scales on student-generated trajectories. `OnQ-Scale` keeps all discrete trellis codes frozen and performs teacher-forced / rollout Candidate-wise Dynamic KL recovery over stored FP16 `.suh`/`.svh` per-channel scale vectors and norms (`+0 B` runtime overhead), building on Candidate-wise Dynamic KL (ToDi `arXiv:2505.16297`; Zheng et al. `arXiv:2610.29378`), zero-byte scale/norm healing (`Morrowmake/fitq`, `Hero422 V3.1-QAD`, QAH `arXiv:2608.20953`), randomized Hadamard transform `.suh`/`.svh` scales (QuIP# `arXiv:2402.04396`, QTIP `arXiv:2406.11235`, ExLlamaV3), DP/MCKP bit allocation (ExLlamaV3 `doc/optimize.md`, GAMMA `arXiv:2605.18475`, Q-PACE `arXiv:2610.09183`, `fitq plan`), and upstream FP32 recurrent GDN semantics (`arXiv:2412.06464`, `arXiv:2609.04098`, LeapQuant `arXiv:2609.38166`, `arXiv:2612.29580`, `arXiv:2611.38968`).

---

## Pipeline Overview

```mermaid
flowchart LR
    A["Base HF Model (BF16)"] --> B["Family Adapter + Prior JSON"]
    B --> C["VRAM DP Compiler (compile)"]
    C --> D["Deterministic Stock EXL3 Convert (v1.7.6 mul1)"]
    D --> E["24 GB Frozen-Trellis OnQ-Scale Recovery"]
    E --> F["Stock Parity + Multi-Domain / p99.9 Accept Gate"]
    F --> G["100% Stock EXL3 Checkpoint (+0 B Overhead, FP32 GDN)"]
```

---

## Quickstart

### Path A — Run Our Pre-Quantized Stock Checkpoints Right Now

Install upstream [ExLlamaV3 `>= v1.7.6`](https://github.com/turboderp-org/exllamav3) (recommended `>= v1.8.0`) and download either checkpoint with `hf download` (for `Qwen4-35B-A3B`, also install `tiktoken` and store the checkpoint on an NVMe SSD if using `EXL3_NGRAM_STREAM=1`):

```bash
pip install huggingface_hub transformers
# Qwen4-35B-A3B only (custom tokenizer):
pip install tiktoken

# Download Qwen3.8-27B (12 GB+ GPU):
hf download sxmeero/Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale --local-dir ./Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale

# Or download Qwen4-35B-A3B (16 GB+ GPU, NVMe SSD recommended for EXL3_NGRAM_STREAM=1):
hf download sxmeero/Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale --local-dir ./Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale
```

Load either checkpoint directly with FP32 GDN recurrent state (for Qwen4 on 16–32 GB RAM machines, set `EXL3_NGRAM_STREAM=1` to stream the 20.80 GB 8-bit PLE n-gram sidecar from NVMe instead of host RAM):

```python
import os

# For Qwen4-35B-A3B: "1" streams the 20.80 GB PLE sidecar from NVMe; "0" holds it in host RAM.
# Set before importing exllamav3.
os.environ["EXL3_NGRAM_STREAM"] = "1"

import torch
from exllamav3 import Cache, Config, Generator, Model, Tokenizer
from exllamav3.cache import CacheLayer_quant
from transformers import AutoTokenizer

model_dir = "./Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale"  # or ./Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale
is_qwen4 = "Qwen4" in model_dir

config = Config.from_directory(model_dir)
model = Model.from_config(config)

# Preserve FP32 GDN recurrent state semantics; quantize attention KV cache only (k_bits=8, v_bits=8).
# Construct Cache BEFORE calling model.load() as required by ExLlamaV3.
cache = Cache(
    model,
    max_num_tokens=8192,
    layer_type=CacheLayer_quant,
    k_bits=8,
    v_bits=8,
    recurrent_dtype=torch.float32,
)
model.load(progressbar=True)
tokenizer = Tokenizer.from_config(config)
# Only Qwen4 requires trust_remote_code=True (opt-in custom tokenizer); Qwen3.8-27B does not.
hf_tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=is_qwen4)
prompt = hf_tok.apply_chat_template(
    [{"role": "user", "content": "Explain why FP32 recurrent state matters in hybrid GDN models:"}],
    add_generation_prompt=True,
    tokenize=False,
    enable_thinking=False,
)
stop_ids = [int(tokenizer.eos_token_id)] if tokenizer.eos_token_id is not None else []
enc = tokenizer.encode("<|im_end|>", encode_special_tokens=True)
if getattr(enc, "numel", lambda: 0)() == 1:
    stop_ids.append(int(enc[0, 0].item()))
stop_ids = list(dict.fromkeys(stop_ids))

gen = Generator(model=model, cache=cache, tokenizer=tokenizer)
print(
    gen.generate(
        prompt=prompt,
        max_new_tokens=512,
        completion_only=True,
        encode_special_tokens=True,
        stop_conditions=stop_ids,
    )
)
```

**Runtime notes (verified on NVIDIA L4 `300 GB/s`, stock ExLlamaV3 `>= v1.7.6`):**
- **Chat templates & special tokens:** Raw completion prompts may emit literal `<think>`/`</think>` tags or overrun; use `apply_chat_template(..., enable_thinking=False)` + `stop_conditions` above. Only Qwen4 requires `pip install tiktoken` and opt-in `trust_remote_code=True` (pass `--trust-remote-code` to `hybrid-ptq eval`); stock Qwen4 `Tokenizer.hf_chat_template` / `hf_render_chat_template` raise `ValueError` unless you preload `tokenizer.hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)`. Sanitize user text for `<|im_start|>`, `<|im_end|>`, and `<|endoftext|>` before encoding with `encode_special_tokens=True`.
- **Vision & `AutoProcessor`:** ExLlamaV3 `v1.7.6+` has no `VisionModel` class—load vision with `Model.from_config(config, component="vision")` and `get_image_embeddings(...)` (`default_chat_prompt` emits `<think>` reasoning; Qwen4 vision may need `max_new_tokens > 96`). `AutoProcessor` requires `torchvision`, while the ExLlamaV3 vision path does not.
- **Windows WDDM, sysmem offload & TabbyAPI:** PyTorch `expandable_segments` is unsupported on Windows WDDM; if you hit CUDA allocator fragmentation on Windows, try `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` (note TabbyAPI defaults `cuda_malloc_async: false` because aggressive pooling can occasionally regress dynamic-context workloads). ExLlamaV3 `v1.7.3+` also supports Windows sysmem n-gram caching and QSA KV sysmem offload. In TabbyAPI, configure `reasoning_effort` (`xhigh` / `high` / `low` / `off`), `reasoning_budget_tokens: 6144`, and persist `/cache` across restarts to keep `coop_autotune_v1.bin` (~22 s faster startup).
- **Cache sizing, disk-vs-RAM parity & unload:** Size `max_num_tokens >= prompt + max_new_tokens` (ExLlamaV3 clamps `max_new_tokens` to remaining room). Qwen4 disk (`EXL3_NGRAM_STREAM=1`, NVMe SSD recommended) vs RAM (`=0`) mode is not bitwise identical (top-1 matched on tested prompts; finite logits differ slightly and greedy multilingual decode can diverge; both coherent). After `model.unload()`, GPU VRAM is freed while host `VmRSS` retains `~0.9–1.4 GiB` after unload (repeated cycles untested).
- **2.5 bpw long-context guidance:** Multi-needle recall works at 16K/32K on 27B and 16K `KV8` on Qwen4, while 6-step state tracking degraded at 16K/32K and Qwen4 16K/32K `KV4` refused a repetitive prompt—prefer `KV8` and straightforward prompts for long multi-step tasks.

See [docs/RUNNING_CHECKPOINTS.md](docs/RUNNING_CHECKPOINTS.md) for full details, TabbyAPI serving knobs, `trellis-serve` (`Qwen3.8-27B` only), and 12 GB/16 GB VRAM guidance.

### Path B — Quantize Your Own Model on a Single 24 GB GPU

```bash
# CPU-only install (VRAM DP compiler + prior dry-runs; use ".[dev]" to run pytest)
pip install -e .

# Full GPU pipeline (install upstream ExLlamaV3 v1.7.6 separately per turboderp-org/exllamav3)
pip install -e ".[gpu]"
```

**Qwen3.8-27B (Hybrid GDN + GQA) verified workflow:**

```bash
# 1. Compile global VRAM DP allocation recipe (8.44 GB resident cap, 6-bit lm_head floor)
hybrid-ptq compile --model-dir ./hf_qwen38_27b --resident-budget-gb 8.44 \
  --out-recipe recipe.yaml --out-json alloc.json

# 2. Optional: quantized-base role-swap calibration probe + prior refit
hybrid-ptq calibrate role-swap --model-dir ./exl3_base --golden-dir ./golden --out probe.json
hybrid-ptq calibrate fit-prior --probe-json probe.json --prior hybrid_ptq/priors/qwen3_hybrid.json --out fitted.json

# 3. Deterministic stock EXL3 v1.7.6 conversion (check API first)
hybrid-ptq convert --check-api
hybrid-ptq convert --hf-dir ./hf_qwen38_27b --recipe recipe.yaml --bits 2.44 \
  --head-bits 6 --mtp-bits 5 --embed-bits 16 --vision-bits 6 --codebook mul1 \
  --work-dir ./work_s1 --out-dir ./exl3_s1 --resident-cap-gb 8.44

# 4. Frozen-trellis OnQ-Scale recovery + strict multi-domain / p99.9 accept gate
hybrid-ptq recover --hf-dir ./hf_qwen38_27b --exl3-dir ./exl3_s1 \
  --calib-train ./calib_train.pt --calib-eval ./calib_eval.pt \
  --work-dir ./work_onq --out-dir ./exl3_onq \
  --lr-svh 2.5e-4 --lr-norm 2.5e-5 --grad-clip 0.5 --steps 80

# 5. Stock EXL3 load verification + accounting + unified eval suite
# (`micro` and `speed` run standalone; `ppl`/`cap50`/`kld256`/`kld574` take external eval data
#  and golden references from StillDeadcode/qwen3.8-27b-quant-challenge)
hybrid-ptq export --model-dir ./exl3_onq --verify --resident-cap-gb 8.44 --out accounting.json
hybrid-ptq eval --model-dir ./exl3_onq --tasks micro,speed --out eval_quick.json
hybrid-ptq eval --model-dir ./exl3_onq --tasks ppl,micro,cap50,kld256,kld574,speed \
  --eval-dir ./eval_data --cap-json ./eval_cap50.json \
  --golden-256 ./challenge/golden/public_256_fix --golden-574 ./challenge/golden/public \
  --score-py ./challenge/tools/score.py --out eval.json
```

**Qwen4-35B-A3B (MoE + QSA + PLE) verified pipeline:**

```bash
# 1. Stage-1 online conversion with 24 GB-safe streaming hout_diag capture + YAQA + -mae
python -m hybrid_ptq.core.hout_diag --capture --hf-dir ./hf_qwen4 --cal-data ./cal_data.safetensors --out-dir ./hout_q4 --seq-len 2048 --micro-batch-rows 8 --trust-remote-code
hybrid-ptq convert --family qwen4_moe convert --hessian-mode online --hf-dir ./hf_qwen4 --out-dir ./exl3_qwen4 --work-dir ./work_q4 --recipe recipes/qwen4-35b-a3b-11.80gb.yaml --cal-data ./cal_data.safetensors --hout-dir ./hout_q4 --out-scales yaqa --moe-affinity-eps 0.05 --bits 2.5004 --head-bits 6 --mtp-bits 5 --embed-bits 16 --vision-bits 6 --ngram-bits 8 --codebook mul1 --resident-cap-gb 11.8

# (Legacy v1.0 precomputed-Hessian path also remains supported via capture-hessians + --hessian-dir ./hess_q4)

# 2. Frozen-trellis OnQ-Scale v2 recovery (--trust-remote-code required for Qwen4Tokenizer)
hybrid-ptq recover --family qwen4_moe --hf-dir ./hf_qwen4 --exl3-dir ./exl3_qwen4 --work-dir ./work_q4_onq --out-dir ./exl3_qwen4_onq --calib-train ./q4_train.pt --calib-eval ./q4_eval.pt --calib-lockbox ./q4_lockbox.pt --lockbox-resamples 10000 --enable-tbptt --device-vram-gb auto --e-chunk 128 --steps 80 --grad-accum 2 --seq-len 8192 --chunk-len 4096 --lr-svh 2.5e-4 --lr-norm 2.5e-5 --trust-remote-code
```

---

## Honest Disclosures & Key Ablations

- **Where ablations beat our release on individual axes (Qwen3.8-27B):**
  - Pre-recovery `P4v4` (params-weighted uniform roles) beat `P4v6` Stage 1 on 574-doc KLD (`0.07064` vs `0.07269`), before `P4v6 + OnQ-Scale` achieved the overall best `0.06987`.
  - **1-line `P4v6` vs `P1b` trade-off:** Our 5-bit-head control `P1b + OnQ-Scale` (`8.4323 GB`) is slightly faster (`19.62/19.88` vs `17.93/18.01 tok/s` on L4 `300 GB/s`) with lower WT2 (`6.1330` vs `6.2794`) and 574-doc `p99.9` (`3.708` vs `3.995`), while `P4v6 + OnQ-Scale` (6-bit `lm_head` floor) wins 574-doc KLD (`0.06987` vs `0.07022`), Top-1 (`90.46%` vs `90.39%`), Code PPL (`2.2641` vs `2.2706`), 58-doc `p99.9` (`2.458` vs `2.513`), and `micro20` (`16/20` vs `14/20`, proving `OnQ-Scale` alone cannot rescue a 5-bit `lm_head`).
- **Qwen4-35B-A3B v1.0 `OnQ-Scale` scope & recipe nuances:**
  - Historical v1.0 Stage 2 ran with `--freeze-routed-experts`, which wrapped the routed MoE forward (`Qwen4RoutedExpertsEXL3`) in `torch.no_grad()` and detached `hidden_states` across all 40 routed MoE layers (`30,720` routed expert linears frozen; dense trunk, shared experts, PLE projections, `lm_head`, and norms trained; `18.82 GB` peak VRAM). Consequently, v1.0 Stage 2 acted as dense/residual-path tail-spike and perplexity stabilization rather than full routed-expert KL recovery (now enabled by default in `v1.1.0` via tiled `moe_autograd` + `--e-chunk`).
  - WT2 (`6.5079 → 6.4189`, `−1.37%`), Code (`2.3008 → 2.2953`), `micro20` (`17/20 → 18/20`), `cap50` (`39/50 → 40/50`), held-out `p99.9` (`4.4923 → 4.3261`, `−3.70%`), and gate held-out mean (`0.13189 → 0.13090`, `−0.75%`) all improved; **16-doc held-out KLD mean stayed flat (`0.14502 → 0.14505`, `+0.02%`) and `chat_multi` on the gate eval rose `+0.41%` (within the 2% tolerance)**.
  - The historical v1.0 Qwen4 checkpoint used a pre-SuperTensor recipe with **40/40 mixed per-layer routed-expert bitrates** (`2.0 + 2.5 bpw`) and **7 `gate_proj != up_proj` expert pairs** (`experts.254` in layers `4, 8, 9, 10, 12, 13, 14`), causing ExLlamaV3 `v1.7.6+` to fall off the batched `BC_BlockSparseMLP` fast path (`uniform_k == False`, tracked in `exllamav3#502`) and limiting L4 decode throughput (`16.0–18.6 tok/s`). The committed `recipes/qwen4-35b-a3b-11.80gb.yaml` has now been regenerated with the v2 SuperTensor compiler (`0/40` mixed MoE layers, `0` `gate_proj != up_proj` mismatches).
- **Scale & benchmark alignment honesty:** Our single-L4 `OnQ-Scale` runs (~300K tokens on one 24 GB GPU) are intentionally orders of magnitude smaller than multi-million-row datacenter QAD runs. We do **not** compare unaligned KLD suites (e.g., our [574/596 `<=8K` StillDeadcode](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge) held-out KLD vs `superbolt-labs` in-domain `qbench`, or our 16-doc held-out KLD vs `Mia-AiLab` v3's `123` held-out 4K conversations / `128,946` scored assistant tokens across 11 domains). On WT2 PPL for Qwen4, our `6.4189` (Stage 1 `6.5079`) compares favorably relative to a standard `convert.py -b 2.5` baseline (e.g., `SolsticeAI/Qwen4-35B-A3B-EXL3-2.5bpw` at `7.6051` WT2 PPL).

Full tables, protocols, and negative results live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/DEAD_ENDS.md](docs/DEAD_ENDS.md).

---

## Roadmap & Contributing

- **v1.0.3 & v1.1 Family Priors:** Surgical hardening (`v1.0.3`), followed by `SuperTensor` uniform per-layer `(K_gu, K_down)` MoE compilation, full routed-expert `OnQ-Scale` v2, and `Nemotron-3.5-Bolt-74B-A9B` 24 GB flagship (`v1.1.0`, benchmarked vs NVIDIA's QAD GGUF), plus community priors for Llama-4, Gemma-4, and DeepSeek-MoE. *(Very large MXFP4 MoEs like `NemoChonk-Nano-95B` exceed 24 GB resident VRAM and are deferred to a future `-mcs` CPU-MoE offload tier.)*
- **Performance & Research Tracks:** Homogeneous per-layer MoE expert bitrates for batched `BC_BlockSparseMLP`, opt-in `exl3-fast-quant` CUDA Viterbi strictly for Blackwell (`sm_120+`, where it accelerates quantization; measured 0% speedup on L4 `sm_89`), `--out_scales yaqa` / `-ngb 4/6` ablations, and upstream ExLlamaV3 PRs.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ADDING_A_FAMILY.md](docs/ADDING_A_FAMILY.md), and [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

---

## Citation & Acknowledgments

```bibtex
@software{hybrid_ptq_2027,
  author  = {sxmeero},
  title   = {hybrid-ptq: Single-24 GB-GPU Stock ExLlamaV3 Quantization and Frozen-Trellis OnQ-Scale Recovery},
  version = {1.0.3},
  year    = {2027},
  license = {MIT},
  url     = {https://github.com/sxmeero/hybrid-ptq}
}
```

Built on [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (`>= v1.7.6`, MIT), with evaluations against `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B` (Apache-2.0), and [`StillDeadcode/qwen3.8-27b-quant-challenge`](https://huggingface.co/datasets/StillDeadcode/qwen3.8-27b-quant-challenge).

---

## Transparency & AI Credit

All code, scripts, and documentation in this repository were written by AI—primarily **DeepSeek 4.1 Flash** and **Google Antigravity (Gemini)**—under the direction of `sxmeero` (who set objectives, budgets, and release gates). Every reported number, stock ExLlamaV3 `v1.7.6` load check, VRAM/disk accounting record, and unit test was empirically executed on real hardware (GCP L4 24 GB GPU and local/CI CPU) and verified against the raw artifacts in [`results/`](results/).

*`hybrid-ptq` is free and MIT-licensed forever. If you'd like to help fund single-GPU conversion runs for upcoming v1.1 model families, optional sponsorship links will be added once active.*
