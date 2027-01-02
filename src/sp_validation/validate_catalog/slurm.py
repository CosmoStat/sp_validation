"""Candide-safe Slurm submission helper for ``spv-check`` (stdlib-only)."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .. import container as spv_container

DEFAULT_PARTITION, DEFAULT_EXCLUDE, DEFAULT_NICE = "comp,pscomp", "n08,n17", 300
DEFAULT_CPUS, DEFAULT_MEM, DEFAULT_TIME, MAX_POLITE_CPUS = 16, "64G", "02:00:00", 24
CANDIDE_BINDS = ("/n08data", "/n17data", "/n23data1", "/automnt", "/scratch", "/home")
SLURM_VALUE_FLAGS = frozenset(
    {
        "--partition",
        "--exclude",
        "--cpus",
        "--mem",
        "--time",
        "--nice",
        "--job-name",
        "--container",
        "--log-dir",
        "--binds",
        "--slurm-extra",
    }
)
SLURM_BOOL_FLAGS = frozenset({"--slurm", "--slurm-dry-run", "--allow-large"})


@dataclass(frozen=True)
class SlurmSpec:
    out_dir: Path
    job_name: str
    partition: str = DEFAULT_PARTITION
    exclude: str = DEFAULT_EXCLUDE
    cpus: int = DEFAULT_CPUS
    mem: str = DEFAULT_MEM
    time_limit: str = DEFAULT_TIME
    nice: int = DEFAULT_NICE
    container_image: str | None = None
    log_dir: Path | None = None
    binds: tuple[str, ...] | None = None
    python_path: str | None = None
    allow_large: bool = False
    extra_sbatch: tuple[str, ...] = ()


def strip_slurm_args(argv: list[str]) -> list[str]:
    """Remove Slurm-submission flags from ``argv`` for inside-job execution."""
    cleaned, i = [], 0
    while i < len(argv):
        tok = argv[i]
        if tok in SLURM_BOOL_FLAGS or any(
            tok.startswith(f"{f}=") for f in SLURM_VALUE_FLAGS | SLURM_BOOL_FLAGS
        ):
            i += 1
        elif tok in SLURM_VALUE_FLAGS:
            i += 2
        else:
            cleaned.append(tok)
            i += 1
    return cleaned


def resolve_container_image(explicit: str | None = None) -> str:
    return (
        os.path.expanduser(explicit) if explicit else spv_container.resolve_image()[0]
    )


def default_binds() -> tuple[str, ...]:
    if env := os.environ.get("SPV_APPTAINER_BINDS"):
        return tuple(b.strip() for b in env.split(",") if b.strip())
    return tuple(p for p in CANDIDE_BINDS if os.path.exists(p)) or ("/home",)


def default_pythonpath() -> str:
    parts = [str(Path(__file__).resolve().parents[2])]
    for item in os.environ.get("PYTHONPATH", "").split(":"):
        if item and item not in parts:
            parts.append(item)
    return ":".join(parts)


def render_sbatch_script(spec: SlurmSpec, forward_argv: list[str]) -> str:
    """Render an executable Candide-safe Slurm sbatch script for ``spv-check``."""
    if spec.cpus < 1:
        raise ValueError(f"--cpus must be >= 1, got {spec.cpus}")
    if spec.cpus > MAX_POLITE_CPUS and not spec.allow_large:
        raise ValueError(
            f"--cpus={spec.cpus} exceeds polite limit {MAX_POLITE_CPUS}; pass --allow-large to override."
        )

    out_dir = spec.out_dir.resolve()
    log_dir = (spec.log_dir or (out_dir / "logs")).resolve()
    image = resolve_container_image(spec.container_image)
    binds = spec.binds if spec.binds is not None else default_binds()
    pypath = spec.python_path if spec.python_path is not None else default_pythonpath()
    inner = list(forward_argv)
    if not any(t in ("--threads", "-j") or t.startswith("--threads=") for t in inner):
        inner.extend(["--threads", "__SLURM_CPUS__"])
    quoted = " ".join(
        '"${SLURM_CPUS_PER_TASK}"' if a == "__SLURM_CPUS__" else shlex.quote(a)
        for a in inner
    )
    bind_flags = " ".join(f"-B {shlex.quote(b)}" for b in binds)

    return "\n".join(
        [
            "#!/bin/bash",
            f"#SBATCH -J {spec.job_name}",
            f"#SBATCH -p {spec.partition}",
            f"#SBATCH --exclude={spec.exclude}",
            f"#SBATCH --nice={int(spec.nice)}",
            "#SBATCH -n 1",
            f"#SBATCH -c {int(spec.cpus)}",
            f"#SBATCH --mem={spec.mem}",
            f"#SBATCH -t {spec.time_limit}",
            "#SBATCH --propagate=NONE",
            f"#SBATCH -o {log_dir}/%x-%j.out",
            f"#SBATCH -e {log_dir}/%x-%j.err",
            *(f"#SBATCH {extra}" for extra in spec.extra_sbatch),
            "",
            "ulimit -Su hard",
            "set -euo pipefail",
            "",
            'WORK_TMP="/scratch/${USER}/${SLURM_JOB_ID:-$$}"',
            'mkdir -p "${WORK_TMP}" 2>/dev/null && [ -w "${WORK_TMP}" ] || {',
            f'    WORK_TMP={shlex.quote(str(out_dir / ".tmp"))}"/${{SLURM_JOB_ID:-$$}}"',
            '    mkdir -p "${WORK_TMP}"',
            "}",
            'mkdir -p "${WORK_TMP}/mpl"',
            "trap 'rm -rf \"${WORK_TMP}\"' EXIT",
            "",
            f"exec apptainer exec --cleanenv {bind_flags} \\",
            f'    --env PYTHONPATH={shlex.quote(pypath)},TMPDIR="${{WORK_TMP}}",MPLCONFIGDIR="${{WORK_TMP}}/mpl",'
            'XDG_CACHE_HOME="${WORK_TMP}",HDF5_USE_FILE_LOCKING=FALSE,PYTHONUNBUFFERED=1,'
            "OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1,NUMBA_NUM_THREADS=1,"
            'SLURM_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK:-1}" \\',
            f"    {shlex.quote(image)} \\",
            f"    python3 -W ignore -m sp_validation.validate_catalog {quoted}",
            "",
        ]
    )


def submit_slurm(
    spec: SlurmSpec, raw_argv: list[str], *, dry_run: bool = False
) -> dict[str, str]:
    """Write the batch script under ``out_dir/logs`` and optionally submit it."""
    script_text = render_sbatch_script(spec, strip_slurm_args(raw_argv))
    log_dir = (spec.log_dir or (spec.out_dir.resolve() / "logs")).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    script_path = log_dir / f"{spec.job_name}.sbatch"
    script_path.write_text(script_text)
    script_path.chmod(0o755)
    if dry_run:
        print(script_text, end="")
        print(f"# Wrote dry-run sbatch script to {script_path}", file=sys.stderr)
        return {"script": str(script_path), "job_id": ""}
    if shutil.which("sbatch") is None:
        raise RuntimeError("sbatch is not on PATH; use --slurm-dry-run to inspect")
    job_id = (
        subprocess.run(
            ["sbatch", "--parsable", str(script_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .split(";")[0]
    )
    print(
        f"Submitted Slurm job {job_id} ({script_path})\nLogs: {log_dir}/{spec.job_name}-{job_id}.out"
    )
    return {"script": str(script_path), "job_id": job_id}
