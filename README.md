# hybrid-ptq

[![CI](https://github.com/sxmeero/hybrid-ptq/actions/workflows/ci.yml/badge.svg)](https://github.com/sxmeero/hybrid-ptq/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![ExLlamaV3 v1.7.6](https://img.shields.io/badge/ExLlamaV3-v1.7.6%20stock-green.svg)](https://github.com/turboderp-org/exllamav3)
[![Hugging Face Checkpoints](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-yellow.svg)](https://huggingface.co/sxmeero)

Shrink frontier dense, hybrid (GDN/Mamba-2), and sparse MoE LLMs to **100% stock ExLlamaV3 safetensors** on a **single 24 GB GPU (~$16–$22/model)**. `hybrid-ptq` pairs hardware-first dynamic programming bit allocation with frozen-trellis **`OnQ-Scale`** KL scale recovery, letting 27B–35B models run locally without custom runtimes, modified kernels, or datacenter budgets.

> **MIT Community Handoff Notice:** This v1.0 release is intentionally handed off to the open-source community under the MIT License—**fork it, merge its components upstream into ExLlamaV3 / `trellis-serve`, overtake it, or open an issue to collaborate on new model families.**

---

## Verified v1.0 Reference Checkpoints (100% Stock ExLlamaV3 `v1.7.6` `mul1`)

![hybrid-ptq v1.0 Verified Stock ExLlamaV3 Benchmarks](docs/assets/benchmarks.png)

Both reference checkpoints load in unmodified upstream ExLlamaV3 `v1.7.6` (`custom_keys=[]`), preserve upstream FP32 GDN recurrent state semantics, and are licensed under **Apache-2.0** (matching their upstream Qwen base models).

| Model (Checkpoint) | Target GPU | Resident GPU VRAM (`GB` / `GiB`) | Host-RAM & Sidecar Footprint | Key Quality Metrics | L4 Decode (`KV8` / `KV4`, FP32 GDN) | Single-L4 Total Cost | Checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.8-27B** (`P4v6 + OnQ-Scale`, `step48, α=0.5`) | 12 GB+ | **8.44 GB** (`7.86 GiB`) *(actual `8.4378 GB`)* | `2.54 GB` (`2.37 GiB`) BF16 embed in host RAM · `0.27 GB` 5-bit MTP · `0.57 GB` 6-bit vision (`11.82 GB` safetensors; `11.84 GB` full repo) | 574-doc KLD **0.06987** (Top-1 **90.46%**, p99.9 `3.995`) · WT2 `6.2794` · Code `2.2641` · `micro20` **16/20** · `cap50` **43/50** | `17.93` / `18.01` tok/s *(prefill `~1,080` tok/s)* | ~$21–22 *(incl. ablations)* | [🤗 Apache-2.0](https://huggingface.co/sxmeero/Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale) |
| **Qwen4-35B-A3B** (`P1 + OnQ-Scale`, `step80, α=0.75`, frozen routed experts) | 16 GB+ | **11.80 GB** (`10.99 GiB`) *(actual `11.7977 GB`)* | `1.02 GB` (`0.95 GiB`) BF16 embed in host RAM · **`20.80 GB` (`19.37 GiB`) 8-bit PLE n-gram sidecar (`0 B` GPU VRAM; NVMe `3.34 GiB` host RAM or full RAM `22.70 GiB`)** · `0.56 GB` MTP · `0.56 GB` vision (`34.73 GB` safetensors; `34.83 GB` full repo) | WT2 **6.4189** · Code **2.2953** · `micro20` **18/20** · `cap50` **40/50** · 16-doc held-out KLD `0.14505` (p99.9 **4.3261**, Top-1 **86.86%**, PPL ratio **1.0036**) | RAM: `16.68` / `16.02` tok/s · Disk: `16.12` / `16.16` tok/s *(prefill `~1,338–1,364` tok/s)* | ~$16.42 *(11.92 h L4)* | [🤗 Apache-2.0](https://huggingface.co/sxmeero/Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale) |

*GPU memory note (verified on L4): `Qwen3.8-27B` fits comfortably on 12 GB cards (`9.29–9.72 GiB` peak `nvidia-smi` at 8K–32K `KV4`/`KV8`, `2.28–2.71 GiB` free). `Qwen4-35B-A3B` loads at `11.54–11.57 GiB` idle (`10.99 GiB` resident weights) and peaks at `12.20–12.24 GiB` `nvidia-smi` at 8K `KV4`/`KV8` (`16K/32K KV4` peaks `12.26–12.40 GiB`; `4-way batch` peak `12.61 GiB` — overflows a 12 GiB card at 8K full-GPU; **16 GB+ GPU recommended**), while disk streaming (`EXL3_NGRAM_STREAM=1`) peaks at just `3.34 GiB` host RAM vs `22.70 GiB` in RAM mode (`=0`).*

---

## Why `hybrid-ptq`?

Existing low-bit workflows typically trade off one of three constraints: requiring full unquantized BF16 VRAM for sensitivity sweeps, relying on custom container formats and forked runtimes, or needing multi-GPU or unpublished QAD pipelines. `hybrid-ptq` is an MIT-licensed toolkit that complements upstream ExLlamaV3 to close that gap on a **single 24 GB GPU**:

- **100% stock ExLlamaV3 `v1.7.6` (`mul1`):** Zero custom CUDA kernels, zero engine forks, zero non-standard containers—runs out of the box in ExLlamaV3, TabbyAPI, `trellis-serve`, and vLLM XPU.
- **Hardware-first global VRAM DP compiler:** Places `lm_head` (`>= 6-bit` floor) and all trunk tensors inside a single exact resident byte budget (`--resident-budget-gb`), with analytic stored FP16 `.suh`/`.svh` per-channel scale-vector overhead, non-quantized FP16/FP32 guard accounting, and declarative per-family JSON priors (`hybrid_ptq/priors/`).
- **Frozen-trellis `OnQ-Scale` recovery with strict multi-domain gating:** Keeps discrete EXL3 trellis codes frozen and tunes only stored FP16 `.suh`/`.svh` per-channel scale vectors and RMSNorm/GatedRMSNorm weights in ~18–19 GB VRAM (`+0 B` checkpoint overhead), protected by a mandatory stock-EXL3 forward parity check and multi-domain / `p99.9` tail-KLD accept gate with `{1.0, 0.75, 0.5}` alpha-blend fallback.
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

Install upstream [ExLlamaV3 `v1.7.6+`](https://github.com/turboderp-org/exllamav3) and load either checkpoint directly with FP32 GDN recurrent state (for Qwen4 on 32 GB RAM machines, set `EXL3_NGRAM_STREAM=1` to stream the 20.80 GB 8-bit PLE n-gram sidecar from NVMe instead of host RAM):

```python
import os

# For Qwen4-35B-A3B: "1" streams the 20.80 GB PLE sidecar from NVMe; "0" holds it in host RAM.
# Set before importing exllamav3.
os.environ["EXL3_NGRAM_STREAM"] = "1"

import torch
from exllamav3 import Cache, Config, Generator, Model, Tokenizer
from exllamav3.cache import CacheLayer_quant
from transformers import AutoTokenizer

model_dir = "./Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale"  # or Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale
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
hf_tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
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

**Runtime notes (verified on L4, stock ExLlamaV3 `v1.7.6`):**
- **Chat templates & special tokens:** Raw completion prompts may emit literal `<think>`/`</think>` tags or overrun; use `apply_chat_template(..., enable_thinking=False)` + `stop_conditions` above. On Qwen4, stock `Tokenizer.hf_chat_template` / `hf_render_chat_template` raise `ValueError` unless you preload `tokenizer.hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)`. Sanitize user text for `<|im_start|>`, `<|im_end|>`, and `<|endoftext|>` before encoding with `encode_special_tokens=True`.
- **Vision & `AutoProcessor`:** ExLlamaV3 `v1.7.6` has no `VisionModel` class—load vision with `Model.from_config(config, component="vision")` and `get_image_embeddings(...)` (`default_chat_prompt` emits `<think>` reasoning; Qwen4 vision may need `max_new_tokens > 96`). `AutoProcessor` requires `torchvision`, while the ExLlamaV3 vision path does not.
- **Cache sizing, disk-vs-RAM parity & unload:** Size `max_num_tokens >= prompt + max_new_tokens` (ExLlamaV3 clamps `max_new_tokens` to remaining room). Qwen4 disk (`EXL3_NGRAM_STREAM=1`) vs RAM (`=0`) mode is not bitwise identical (top-1 matched on tested prompts; finite logits differ slightly and greedy multilingual decode can diverge; both coherent). After `model.unload()`, GPU VRAM is freed while host `VmRSS` retains `~0.9–1.4 GiB` (repeated cycles untested).
- **2.5 bpw long-context guidance:** Multi-needle recall works at 16K/32K on 27B and 16K `KV8` on Qwen4, while 6-step state tracking degraded at 16K/32K and Qwen4 16K/32K `KV4` refused a repetitive prompt—prefer `KV8` and straightforward prompts for long multi-step tasks.

See [docs/RUNNING_CHECKPOINTS.md](docs/RUNNING_CHECKPOINTS.md) for full details, TabbyAPI, `trellis-serve`, and 12 GB/16 GB VRAM guidance.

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
# Clean 64x2048 teacher-forced Hessian capture (auto-runs 8-bit PLE prepare-ngram if missing)
# -> stock EXL3 convert -> frozen-expert OnQ-Scale
python -m hybrid_ptq.core.qwen4_pipeline capture-hessians --hf-dir ./hf_qwen4 --out-dir ./exl3_qwen4 --hessian-dir ./hess_q4 --cal-rows 64 --cal-cols 2048
python -m hybrid_ptq.core.qwen4_pipeline convert --hf-dir ./hf_qwen4 --out-dir ./exl3_qwen4 --work-dir ./work_q4 --recipe recipes/qwen4-35b-a3b-11.80gb.yaml --hessian-dir ./hess_q4 --bits 2.5004 --head-bits 6 --mtp-bits 5 --embed-bits 16 --vision-bits 6 --ngram-bits 8 --codebook mul1 --resident-cap-gb 11.8
python -m hybrid_ptq.core.qwen4_onq --hf-dir ./hf_qwen4 --exl3-dir ./exl3_qwen4 --work-dir ./work_q4_onq --out-dir ./exl3_qwen4_onq --calib-train ./q4_train.pt --calib-eval ./q4_eval.pt --freeze-routed-experts --steps 80 --grad-accum 2 --seq-len 2048 --lr-svh 2.5e-4 --lr-norm 2.5e-5
```

---

## Honest Disclosures & Key Ablations

- **Where ablations beat our release on individual axes (Qwen3.8-27B):**
  - Pre-recovery `P4v4` (params-weighted uniform roles) beat `P4v6` Stage 1 on 574-doc KLD (`0.07064` vs `0.07269`), before `P4v6 + OnQ-Scale` achieved the overall best `0.06987`.
  - Our reviewer control **`P1b + OnQ-Scale`** (5-bit `lm_head`, `8.4323 GB` resident) slightly beat `P4v6 + OnQ-Scale` on WT2 PPL (`6.1330` vs `6.2794`), 574-doc `p99.9` (`3.708` vs `3.995`), and L4 decode speed (`19.62/19.88` vs `17.93/18.01 tok/s`), while `P4v6 + OnQ-Scale` won on 574-doc KLD (`0.06987` vs `0.07022`), Top-1 (`90.46%` vs `90.39%`), Code PPL (`2.2641` vs `2.2706`), 58-doc `p99.9` (`2.458` vs `2.513`), and `micro20` (`16/20` vs `14/20`, proving `OnQ-Scale` alone cannot rescue a 5-bit `lm_head`).
- **Qwen4-35B-A3B `OnQ-Scale` scope & nuances:**
  - Stage 2 used `--freeze-routed-experts` (`30,720` routed expert linears frozen; dense trunk, shared experts, PLE projections, `lm_head`, and norms trained; `18.82 GB` peak VRAM).
  - WT2 (`6.5079 → 6.4189`, `−1.37%`), Code (`2.3008 → 2.2953`), `micro20` (`17/20 → 18/20`), `cap50` (`39/50 → 40/50`), held-out `p99.9` (`4.4923 → 4.3261`, `−3.70%`), and gate held-out mean (`0.13189 → 0.13090`, `−0.75%`) all improved; **16-doc held-out KLD mean stayed flat (`0.14502 → 0.14505`, `+0.02%`) and `chat_multi` on the gate eval rose `+0.41%` (within the 2% tolerance)**.
  - Mixed per-layer routed-expert bitrates (`2.0 + 2.5 bpw`) likely limit fused `MultiLinearEXL3` MoE decode throughput (`16.0–18.6 tok/s` on L4); enforcing uniform per-layer expert bitrates is an immediate optimization target.
- **Scale & benchmark alignment honesty:** Our single-L4 `OnQ-Scale` runs (~300K tokens, ~$16–$22/model) are intentionally orders of magnitude smaller than multi-million-row datacenter QAD runs. We do **not** compare unaligned KLD suites (e.g., our 574-doc held-out KLD vs `superbolt-labs` in-domain `qbench`, or our 16-doc held-out KLD vs `Mia-AiLab` 215-conv). On WT2 PPL for Qwen4, our `6.4189` (Stage 1 `6.5079`) compares favorably relative to a standard `convert.py -b 2.5` baseline (e.g., `SolsticeAI/Qwen4-35B-A3B-EXL3-2.5bpw` at `7.6051` WT2 PPL).

Full tables, protocols, and negative results live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/DEAD_ENDS.md](docs/DEAD_ENDS.md).

---

## Roadmap & Contributing

- **v1.1 Family Priors:** `Nemotron-3.5-Bolt-74B-A9B` (benchmarked vs NVIDIA's 24 GB QAD GGUF), `NemoChonk-Nano-95B-A7B-Preview`, plus community priors for Llama-4, Gemma-4, and DeepSeek-MoE.
- **Performance & Research Tracks:** `exl3-fast-quant` CUDA Viterbi integration, uniform per-layer MoE expert bitrates for fused `MultiLinearEXL3`, closed-loop recovery-aware allocation across split projections, and upstream ExLlamaV3 RFCs.
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/ADDING_A_FAMILY.md](docs/ADDING_A_FAMILY.md), and [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

---

## Transparency & AI Credit

All code, scripts, and documentation in this repository were written by AI—primarily **DeepSeek 4.1 Flash** and **Google Antigravity (Gemini)**—under the direction of `sxmeero` (who set objectives, budgets, and release gates). Every reported number, stock ExLlamaV3 `v1.7.6` load check, VRAM/disk accounting record, and unit test was empirically executed on real hardware (GCP L4 24 GB GPU and local/CI CPU) and verified against the raw artifacts in [`results/`](results/).

---

## Citation & Acknowledgments

```bibtex
@software{hybrid_ptq_2027,
  author  = {sxmeero},
  title   = {hybrid-ptq: Single-24 GB-GPU Stock ExLlamaV3 Quantization and Frozen-Trellis OnQ-Scale Recovery},
  version = {1.0.2},
  year    = {2027},
  license = {MIT},
  url     = {https://github.com/sxmeero/hybrid-ptq}
}
```

Built on [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (`v1.7.6`, MIT), with evaluations against `Qwen/Qwen3.8-27B`, `Qwen/Qwen4-35B-A3B` (Apache-2.0), and `StillDeadcode/qwen3.8-27b-quant-challenge`.

*`hybrid-ptq` is free and MIT-licensed forever. If you'd like to help fund single-GPU conversion runs for upcoming v1.1 model families, optional sponsorship links will be added once active.*
