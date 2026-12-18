"""Pytest configuration for River 4 blinded validation tests."""

from __future__ import annotations

import sys
from pathlib import Path

BV_DIR = Path(__file__).resolve().parents[1]
if str(BV_DIR) not in sys.path:
    sys.path.insert(0, str(BV_DIR))

from wave11_nlbias_lens_nz_model import ensure_narcissus_compat  # noqa: E402

ensure_narcissus_compat()
