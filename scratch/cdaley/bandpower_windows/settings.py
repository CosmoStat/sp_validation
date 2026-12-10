"""Paths and bins shared by the bandpower-window checks."""

from pathlib import Path

MOCKS = Path("/scratch/cdaley/unions/analyses/mock-ensemble-release")
OUT = Path("/scratch/cdaley/unions/analyses/pseudo-cl-windows")
BINS = (1, 2, 3, 4)
PAIRS = [(a, b) for a in BINS for b in BINS if a <= b]
