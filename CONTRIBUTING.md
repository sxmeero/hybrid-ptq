# Contributing to `hybrid-ptq`

`hybrid-ptq` is MIT-licensed and intentionally designed for community contributions, forks, and upstream absorption into ExLlamaV3 / `trellis-serve`.

## Local Setup (CPU-Only, < 1 Minute)

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Before Opening a Pull Request

1. **Run unit tests and repository hygiene checks:**
   ```bash
   pytest -m "not gpu" -v
   ```
2. **Run lint and format checks:**
   ```bash
   ruff check .
   ruff format --check .
   ```
3. **Preserve the core invariants:**
   - Output checkpoints must load in unmodified upstream ExLlamaV3 (`v1.7.6+`, `custom_keys=[]`, `mul1`).
   - Hybrid GDN/Mamba recurrent states must default to **FP32** (`mamba_ssm_dtype = "float32"`).
   - Never commit model weights (`*.safetensors`, `*.pt`, `*.gguf`), raw multi-MB VM logs (`*.log`), machine-local paths, personal emails, or vendored dataset JSONL rows.
   - Keep Apache-2.0 base-model tokenizer/processor Python modules inside Hugging Face checkpoint repos—never copy them into this MIT code repository.

## Adding a New Model Family

See [docs/ADDING_A_FAMILY.md](docs/ADDING_A_FAMILY.md) for the 2-file pattern (`hybrid_ptq/adapters/<arch>.py` + `hybrid_ptq/priors/<family>.json`) and VRAM dry-run checklist.
