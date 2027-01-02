"""hybrid_ptq: clean MIT toolkit for stock-EXL3 hybrid-model quantization.

Public surface:
    adapters  - family adapters (role taxonomy, normalized depth, FP32 guards)
    core      - vram_compiler, calibrate, convert_exl3, onq_trainer, accept_gate,
                export_stock, eval_suite
    priors    - portable family priors (JSON)
    cli       - single entry point: compile / calibrate / convert / recover / export / eval
"""

from __future__ import annotations

__version__ = "1.0.3"
