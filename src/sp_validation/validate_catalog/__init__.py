"""One-command validation suite for weak-lensing shear catalogues.

Provides the ``spv-check`` CLI (``tiles``, ``page``, and ``run`` subcommands),
Python orchestrator, and shared shape-validation primitives. By default,
``spv-check`` runs strictly blinded and omits B-modes so pre-registered
single-look B-mode tests are never triggered accidentally; pass ``--bmodes``
(or ``--preset bmodes|3x2pt|all``) to include the Paper II B-mode suite.

Top-level imports stay stdlib-only so login-node ``--slurm`` submission and
``--help`` never load BLAS or OpenMP runtimes.
"""

from __future__ import annotations

ALL_TESTS: tuple[str, ...] = (
    "catalog_summary",
    "psf_object",
    "preferred_axis",
    "systematic_splits",
    "psf_scale",
    "bmodes_config",
    "bmodes_harmonic",
    "tangential_nulls",
    "nulls_3x2pt",
)
BMODE_TESTS: tuple[str, ...] = ("bmodes_config", "bmodes_harmonic")
DEFAULT_TESTS: tuple[str, ...] = tuple(t for t in ALL_TESTS if t not in BMODE_TESTS)
PRESETS: dict[str, tuple[str, ...]] = {
    "default": DEFAULT_TESTS,
    "shapes": (
        "catalog_summary",
        "psf_object",
        "preferred_axis",
        "systematic_splits",
        "psf_scale",
        "tangential_nulls",
    ),
    "3x2pt": ALL_TESTS,
    "bmodes": ("catalog_summary", "bmodes_config", "bmodes_harmonic", "preferred_axis"),
    "all": ALL_TESTS,
    "quick": ("catalog_summary", "psf_object", "preferred_axis", "systematic_splits"),
}
_PRIMITIVE_EXPORTS = frozenset(
    {
        "accumulate_slice_branch",
        "cell_calibration_lookup",
        "contract_fixed_weight_sums",
        "iter_metacal_branches",
        "load_selection_config",
        "measure_joint_slices",
        "measure_mcal_fft",
        "measure_slices",
        "resolve_data_file",
        "rounded_size_snr",
        "selection_fingerprint",
    }
)


def resolve_tests(
    preset: str = "default",
    only: list[str] | tuple[str, ...] | None = None,
    skip: list[str] | tuple[str, ...] | None = None,
    *,
    include_bmodes: bool = False,
) -> tuple[str, ...]:
    """Resolve the ordered tuple of test names to run."""
    if preset not in PRESETS:
        raise ValueError(
            f"unknown preset {preset!r}; expected one of {sorted(PRESETS)}"
        )
    selected = set(PRESETS[preset]) | (set(BMODE_TESTS) if include_bmodes else set())
    for flag, items in (("--only", only), ("--skip", skip)):
        if items and (unknown := [t for t in items if t not in ALL_TESTS]):
            raise ValueError(
                f"unknown test(s) in {flag}: {unknown}; available: {list(ALL_TESTS)}"
            )
    if only:
        selected = set(only)
    if skip:
        selected -= set(skip)
    return tuple(t for t in ALL_TESTS if t in selected)


def run_validation(*args, **kwargs):
    from .runner import run_validation as _run

    return _run(*args, **kwargs)


def run_tiles(*args, **kwargs):
    from .shards import extract_tiles as _extract

    return _extract(*args, **kwargs)


def main(argv=None):
    from .cli import main as _main

    return _main(argv)


def __getattr__(name: str):
    if name in _PRIMITIVE_EXPORTS:
        from . import primitives

        return getattr(primitives, name)
    if name == "ValidationConfig":
        from .config import ValidationConfig

        return ValidationConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALL_TESTS",
    "BMODE_TESTS",
    "DEFAULT_TESTS",
    "PRESETS",
    "ValidationConfig",
    "main",
    "resolve_tests",
    "run_tiles",
    "run_validation",
    *sorted(_PRIMITIVE_EXPORTS),
]
