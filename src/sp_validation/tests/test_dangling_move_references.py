"""Back-pressure guard #6: moved internal directories leave no stale refs."""

import subprocess
from pathlib import Path

import pytest

# Add (old_internal_dir, new_location) pairs as the restructuring starts moving
# directories. Empty pre-reorg by design: the harness is the invariant.
#
# Entries here are *fully retired* paths: the old path string must no longer
# appear anywhere. Extractions-in-place do NOT belong here. The top-level
# ``glass_mock/`` runner scripts live in ``scripts/glass_mock/``.
# The bare string ``glass_mock`` is still live across the workflow, config
# (``glass_mocks:``), and data paths (``results/glass_mock``, mock filenames),
# so registering it would be a false move; the retired path is the top-level
# directory prefix ``glass_mock/`` only as a leading path component, which is
# too coarse to encode as a substring here without false positives.
MOVE_MAP: tuple[tuple[str, str], ...] = (
    (
        "cosmo_inference/notebooks/2D_bmodes_paper_workflow",
        "papers/non_tomographic/bmodes",
    ),
    ("rules/glass_mock_validation.smk", "workflow/rules/glass_mock.smk"),
    ("notebooks/cosmo_val/catalog_paper_plot", "papers/non_tomographic/catalog"),
    (
        "cosmo_inference/notebooks/2D_harmonic_space_cosmic_shear_plots",
        "papers/non_tomographic/harmonic",
    ),
    ("notebooks/cosmo_val", "cosmo_val"),
    ("notebooks/params.py", "scripts/calibration/params.py"),
    (
        "cosmo_inference/notebooks/2D_cosmic_shear_consistency",
        "papers/non_tomographic/consistency",
    ),
    ("sp_validation.info", "sp_validation.version (__version__); __name__ dropped"),
    ("sp_validation/util.py", "sp_validation/format.py"),
    ("run_joint_cat", "catalog_builders"),
    # The catalogue data layer ``cat.py`` became ``catalog.py``. The bare token
    # ``sp_validation.cat`` is a *prefix* of the live ``sp_validation.catalog``
    # / ``sp_validation.catalog_builders`` modules, so registering it would
    # false-positive on every catalog reference (the same trap as ``glass_mock``
    # above). The flat-import form ``sp_validation.cat import`` is unique to the
    # retired module — its next char is a space, never the ``a`` of ``catalog`` —
    # so it traps the dangling import without catching the new name.
    ("sp_validation.cat import", "sp_validation.catalog import"),
    ("sp_validation.glass_mock", "sp_validation.mocks.lightcone"),
    ("sp_validation/glass_mock.py", "sp_validation/mocks/lightcone.py"),
    ("sp_validation.mocks.glass", "sp_validation.mocks.lightcone"),
    ("sp_validation/mocks/glass.py", "sp_validation/mocks/lightcone.py"),
    ("sp_validation.mocks.glass_3x2pt", "sp_validation.mocks.threextwopt"),
    ("sp_validation/mocks/glass_3x2pt.py", "sp_validation/mocks/threextwopt.py"),
    # The v1.4 papers moved under ``papers/non_tomographic/`` when
    # ``papers/tomographic/`` started. The cosmo_val run directory is no paper:
    # it serves both analyses from the top-level ``cosmo_val/``.
    *(
        (f"papers/{paper}", f"papers/non_tomographic/{paper}")
        for paper in ("bmodes", "catalog", "consistency", "harmonic", "realspace")
    ),
    ("papers/cosmo_val", "cosmo_val"),
    ("cosmo_inference/scripts", "papers/non_tomographic"),
)
EXCLUDED_DIRS = {
    ".git",
    ".felt",
    ".pytest_cache",
    ".snakemake",
    ".venv",
    "__pycache__",
    "results",
    "output",
    "outputs",
}


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("could not locate repo root (no pyproject.toml above test)")


def _tracked_files() -> list[Path]:
    """Tracked files via git; full-tree walk where .git is absent.

    The CI image is built from the Git build context — tracked content only,
    no .git directory — so walking the tree there scans exactly the tracked
    set and the guard keeps its teeth in-image.
    """
    root = _repo_root()
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    candidates = (
        [root / name for name in result.stdout.splitlines()]
        if result.returncode == 0
        else [path for path in root.rglob("*") if path.is_file()]
    )
    test_file = Path(__file__).resolve()
    files = []
    for candidate in candidates:
        path = candidate.resolve()
        if path == test_file or any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        files.append(path)
    return files


@pytest.mark.parametrize(("old_internal_dir", "new_location"), MOVE_MAP)
def test_no_dangling_internal_references(old_internal_dir, new_location):
    """Once a move is mapped, the old internal path must disappear from text."""
    hits = []
    for path in _tracked_files():
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        if old_internal_dir in text:
            hits.append(path.relative_to(_repo_root()))

    assert not hits, (
        f"{old_internal_dir!r} moved to {new_location!r}, but stale references "
        f"remain in: {hits}"
    )
