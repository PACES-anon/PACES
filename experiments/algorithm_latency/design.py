"""Exact preceding inputs, populations and order schedule; no new task selection."""
from pathlib import Path
from experiments.shared_face.design import (
    RETAINED_STARTS, CONDITIONS, BUDGETS, MODES, ANCHOR_MODES, REGISTERED_MODES,
    PHASES, TICK_NS, PERIOD, SLOT, RELEASES, TICKS, LIMITS, PRICE,
    payload, validate_frozen, cases, schedule,
)
INPUTS = Path(__file__).resolve().parents[1]/"shared_face/inputs.json"
