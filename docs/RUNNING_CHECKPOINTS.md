# Running Stock EXL3 Checkpoints

Both v1.0 reference checkpoints are **100% stock ExLlamaV3 `>= v1.7.6` `mul1` safetensors** (recommended `>= v1.8.0`, `custom_keys=[]`). No custom forks or patches are required. Minimum floor `>= v1.7.6` covers `CVE-2026-84286`, `CVE-2026-124994`, and `CVE-2026-124996` (see [SECURITY.md](../SECURITY.md)).

---

## Memory Breakdown (Decimal `GB` and Binary `GiB`)

| Checkpoint | Resident GPU VRAM | Host-RAM Embed (`-eb 16`) | PLE N-Gram Sidecar (`0 B` VRAM) | MTP (5-bit) + Vision (6-bit) | Safetensors Disk Size |
| --- | --- | --- | --- | --- | --- |
| `Qwen3.8-27B-EXL3-2.5bpw-h6-OnQScale` | **8.44 GB** (`7.86 GiB`) | 2.54 GB (`2.37 GiB`) | none | 0.27 GB + 0.57 GB | 11.82 GB (`11.01 GiB`) *(full repo `11.84 GB`)* |
| `Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale` | **11.80 GB** (`10.99 GiB`) | 1.02 GB (`0.95 GiB`) | **20.80 GB** (`19.37 GiB`) | 0.56 GB + 0.56 GB | 34.73 GB (`32.35 GiB`) *(full repo `34.83 GB`)* |

---

## Critical Runtime Settings

1. **Preserve FP32 GDN Recurrent State (`recurrent_dtype=torch.float32` / `mamba_ssm_dtype="float32"`):**
   - Keeps all 48 GDN layers (Qwen3.8-27B, ~151 MB) or 30 GDN layers (Qwen4-35B-A3B) in FP32 so slow-head decay does not stall on long contexts.
   - Quantize **attention KV cache only** (`k_bits=8, v_bits=8` or `k_bits=4, v_bits=4`).
2. **Qwen4 PLE N-Gram Sidecar (`EXL3_NGRAM_STREAM`, NVMe SSD Recommended):**
   - **`EXL3_NGRAM_STREAM=1` (Recommended for 16–32 GB RAM machines):** Streams the `20.80 GB` (`19.37 GiB`) 8-bit Layer-2 PLE table from NVMe SSD (~16.1–16.3 tok/s decode, ~1,330–1,364 tok/s cold prefill on NVIDIA L4 `300 GB/s`; avoid HDD/network storage). Set `os.environ["EXL3_NGRAM_STREAM"] = "1"` **before** importing `exllamav3`.
   - **`EXL3_NGRAM_STREAM=0` (For 48–64 GB+ RAM machines):** Keeps the sidecar in host RAM (~16.0–16.7 tok/s decode on L4 `300 GB/s`).
   - **Windows sysmem & QSA offload (`exllamav3 v1.7.3+`):** Upstream ExLlamaV3 `v1.7.3+` supports Windows sysmem n-gram caching and QSA KV sysmem offload.
   - **Mode parity:** Disk (`=1`) vs RAM (`=0`) is not bitwise identical—top-1 matched on tested prompts, but finite logits differed (mean `|Δ| 0.002–0.41`, max `0.02–2.70`) and a 64-token multilingual greedy run diverged at token 5 (both outputs coherent). Treat disk streaming as a host-RAM tradeoff rather than a bitwise-equivalent mode.
3. **Chat Templates, Special Tokens, Cache Room & Vision:**
   - **Qwen4 chat template (`tiktoken` + opt-in `trust_remote_code`):** Install `pip install tiktoken` for Qwen4. Stock `Tokenizer.hf_chat_template` / `hf_render_chat_template` raise `ValueError` (or prompt interactively → `EOFError`) because Qwen4 ships custom tokenizer code. Preload `tokenizer.hf_tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)` (or call `hf_tok.apply_chat_template(..., enable_thinking=False)` directly; pass `--trust-remote-code` to `hybrid-ptq eval`). **`Qwen3.8-27B` does NOT require `trust_remote_code=True` or `tiktoken`.** Note that multi-turn JSON replies may be wrapped in triple-backtick fences—strip fences before strict `json.loads`. `AutoProcessor` additionally requires `torchvision`, while the ExLlamaV3 vision path does not.
   - **Vision API (`v1.7.6+`):** ExLlamaV3 `v1.7.6+` has no `VisionModel` class—load vision via `Model.from_config(config, component="vision")` and `get_image_embeddings(...)`. `default_chat_prompt` emits `<think>` reasoning; Qwen4 vision may need `max_new_tokens > 96`.
   - **Special-token sanitization:** Sanitize user text for `<|im_start|>`, `<|im_end|>`, and `<|endoftext|>` before rendering/encoding with `encode_special_tokens=True`, or they act as real control tokens.
   - **Cache sizing:** Size `max_num_tokens >= prompt tokens + max_new_tokens`; ExLlamaV3 clamps `max_new_tokens` to remaining cache room (e.g., an 8,176-token prompt in an 8,192 cache yields at most 15 new tokens).
4. **Unload Host RAM, MTP & 2.5 bpw Long-Context Guidance:**
   - **`model.unload()` retention:** GPU VRAM returns near baseline (~20–25 MiB torch / ~174–238 MiB `nvidia-smi`), while host `VmRSS` retains `~0.9–1.4 GiB` after unload (allocator/host buffers; repeated load/unload cycles untested).
   - **Built-in 5-bit MTP:** Speculative acceptance is verified (`81.7%` on `Qwen3.8-27B`, `63.9%` on `Qwen4-35B-A3B`), while warmed MTP `tok/s` has not yet been measured on L4. On Qwen4, note `exllamav3#693`: MTP increases PLE disk reads by ~1.79× under `EXL3_NGRAM_STREAM=1` and is workload-dependent (stronger on code than prose).
   - **2.5 bpw long-context limits:** Multi-needle fact recall works at 16K/32K on 27B and 16K `KV8` on Qwen4, while 6-step arithmetic/state tracking degraded at 16K `KV8` / 32K `KV4` (27B counter `25`/`17` vs `20`; Qwen4 `22` vs `20`; 27B 16K `KV4` passed `20`), and Qwen4 16K/32K `KV4` refused a repetitive multi-needle prompt. Prefer `KV8` + straightforward prompts for long multi-step tasks and treat Qwen4 `KV4` long-context accuracy as best-effort.

---

## Consumer GPU Guidance (Measured on NVIDIA L4 `300 GB/s`, Stock ExLlamaV3 `v1.7.6`)

- **`Qwen3.8-27B` (`7.86 GiB` resident — 12 GB+ GPU):** Comfortable fit on 12 GB consumer GPUs (e.g., RTX 3060 12 GB / RTX 4070 12 GB) with **~2.28–2.71 GiB free** at 8K–32K context and FP32 GDN state (~0.14 GiB): measured `nvidia-smi` peak **`9.29 GiB`** (8K `KV4`, `2.71 GiB` free), **`9.43 GiB`** (8K `KV8`, `2.57 GiB` free), and **`9.70–9.72 GiB`** (16K/32K `KV4`/`KV8`, `2.28–2.30 GiB` free), with **`4.51–4.63 GiB`** host RAM (`VmHWM`). Upstream `Qwen/Qwen3.8-27B` ships `crc32.txt` for base file verification.
- **`Qwen4-35B-A3B` (`10.99 GiB` resident — 16 GB+ GPU recommended):** Loads at **`11.54–11.57 GiB`** idle (`nvidia-smi`), peaks at **`12.20–12.24 GiB`** `nvidia-smi` after 4K prefill + 128 decode at 8K `KV4`/`KV8`, **`12.26–12.40 GiB`** at 16K/32K `KV4`, and **`12.61 GiB`** under 4-way batch concurrency (overflows a 12 GiB card at 8K full-GPU).
  - **Host RAM (`VmHWM`):** NVMe disk streaming (`EXL3_NGRAM_STREAM=1`) peaks at just **`3.34 GiB`** host RAM (great for 16–32 GB RAM machines), while RAM mode (`EXL3_NGRAM_STREAM=0`) peaks at **`22.70 GiB`**.
- **Windows WDDM note:** PyTorch `expandable_segments` is unavailable under Windows WDDM. If you encounter CUDA allocator fragmentation on Windows, you can test `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` as a troubleshooting workaround (keep in mind TabbyAPI leaves `cuda_malloc_async: false` by default because aggressive pooling can occasionally regress dynamic-context workloads).

---

## Download & Direct ExLlamaV3 Python Example

```bash
pip install huggingface_hub transformers tiktoken  # tiktoken required for Qwen4 only
hf download sxmeero/Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale --local-dir ./Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale
```

```python
import os

# Set before importing exllamav3; ignored on Qwen3.8-27B, streams PLE from NVMe on Qwen4
os.environ["EXL3_NGRAM_STREAM"] = "1"

import torch
from exllamav3 import Cache, Config, Generator, Model, Tokenizer
from exllamav3.cache import CacheLayer_quant
from transformers import AutoTokenizer

model_dir = "./Qwen4-35B-A3B-EXL3-2.5bpw-h6-OnQScale"
config = Config.from_directory(model_dir)
model = Model.from_config(config)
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
# trust_remote_code=True is needed for Qwen4 only (omit on Qwen3.8-27B).
hf_tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
prompt = hf_tok.apply_chat_template(
    [{"role": "user", "content": "Write a concise Python binary search:"}],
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

## TabbyAPI / `trellis-serve` Notes

- **TabbyAPI (Both Checkpoints):** Point `model_name` at the downloaded folder, set `cache_mode: Q8` (or `Q4`), and keep recurrent/Mamba/GDN state in FP32 (upstream ExLlamaV3 default). Set `EXL3_NGRAM_STREAM=1` in the environment before launching TabbyAPI for Qwen4 on 16–32 GB RAM hosts. Useful serving knobs: `reasoning_effort` (`xhigh` / `high` / `low` / `off`), `reasoning_budget_tokens: 6144`, and persisting `/cache` across restarts to retain `coop_autotune_v1.bin` (~22 s faster startup).
- **`trellis-serve` / vLLM XPU (`Qwen3.8-27B` only):** Loads stock `mul1` `Qwen3.8-27B` safetensors directly. `Qwen4-35B-A3B` (PLE + QSA) is verified on stock ExLlamaV3 `>= v1.7.6` and TabbyAPI only.
