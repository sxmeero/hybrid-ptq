## Summary
- What changed and why?

## Checklist
- [ ] `pytest -m "not gpu" -v` passes locally (including `test_public_hygiene.py`).
- [ ] `ruff check .` and `ruff format --check .` pass with zero errors.
- [ ] Stock ExLlamaV3 (`v1.7.6+`, `mul1`, `custom_keys=[]`) load invariant is intact.
- [ ] Hybrid GDN/Mamba recurrent state defaults to **FP32** (`mamba_ssm_dtype = "float32"`).
- [ ] No model weights, raw VM logs, machine-local paths, personal emails, or vendored dataset rows were added.
- [ ] If adding a family prior, VRAM DP dry-runs pass without budget overshoot.
