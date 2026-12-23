"""Blinds, the theory a blind shifts by, and the call that conceals a SACC.

A blind is a named secret, ``<paths.blinds>/<name>.blind.json``. It is drawn
once, ``python -m sp_validation.blinding init <name>``, and never committed
(``*.blind.json`` is gitignored). The private
``git@github.com:UNIONS-WL/blinds.git`` repository is cloned on each machine to
``~/.sp_validation/blinds`` (mode 0700), the catalogue config's ``paths.blinds``.
Each catalogue entry declares ``blind: none`` (public), ``blind: <name>`` (the
registry's record) or ``blind: <path>/<name>.blind.json`` (a record shipped
with the data, as in a release; :func:`blind_of`, :func:`entry_blind`).

:func:`conceal` adds the blind's shift, t(hidden) − t(fiducial), to every row
of a SACC. A record holds a seed, an envelope and the fiducial point; Smokescreen
draws the hidden (S8, Ωm) from the seed, uniformly in the envelope around the
fiducial. The shift is additive, as in Muir et al. (arXiv:1911.05929). The default
theory, :func:`joint`, shifts cosmic shear by pyccl (:func:`shear`) and galaxy-galaxy
lensing by CLOE JAX to the same hidden point, and leaves galaxy clustering as
measured: the lens positions are public, so a shifted w(theta) set beside one
measured from them would give the hidden point away. Cosmic shear in a 3x2pt vector
is shifted exactly as it is alone, so one blind serves both analyses.

A theory is a function ``theory(params, s)``:

- ``params`` is a dict of parameters with the keys of :func:`fiducial`, the
  fiducial or the hidden point; they differ only in ``S8`` and ``Omega_m``.
- ``s`` is the ``sacc.Sacc`` being concealed: its rows carry a data type, a
  tracer pair and a θ or ℓ tag, its tracers the n(z).
- It returns an array shaped like the data, ``len(s.mean)`` values in the
  order of ``s.data``: the prediction for each row, zero where the cosmology
  has no effect.

For Cℓ_EE/BB/EB bandpowers, for example::

    def my_theory(params, s):
        out = np.zeros(len(s.mean))
        ee = s.indices(sacc_io.CL_EE)
        window = s.get_bandpower_windows(ee)
        out[ee] = window.weight.T @ my_cl_ee(params, window.values)
        return out  # Cℓ_BB and Cℓ_EB stay zero

:func:`no_signal` is the theory of a statistic with no cosmological signal
(ρ/τ).

The host Snakemake loads this module by path, so at import it needs only the
standard library.
"""

import argparse
import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import secrets
from pathlib import Path

REPO_CAT_CONFIG = Path(__file__).parents[2] / "cosmo_val" / "cat_config.yaml"
#: The hidden point's largest offset from the fiducial that :func:`init` allows.
ENVELOPE = {"S8": 0.075, "Omega_m": 0.1}
#: The lens sample :func:`joint` predicts lensing for: its linear biases and
#: magnification slopes at the fiducial point, and the settings of the theory.
LENSES = Path(__file__).parents[2] / "config" / "blinding" / "lenses.json"
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class BlindingError(RuntimeError):
    """A blind cannot be opened or applied; the message carries no hidden value."""


@dataclasses.dataclass(frozen=True)
class Blind:
    """A blind's name and the path of its record; ``none`` has no record."""

    name: str
    path: Path | None = None

    def record(self):
        """The blind's ``{seed, envelope, fiducial}``."""
        return json.loads(self.path.read_text())

    def digest(self):
        """A short hash of the record, which tells two blinds of one name apart and,
        the seed being random, says nothing of the hidden point."""
        if self.path is None:
            return "none"
        return hashlib.sha256(self.path.read_bytes()).hexdigest()[:12]


NONE = Blind("none")


def _shear_file(entry):
    shear = entry.get("shear") if isinstance(entry, dict) else None
    if not isinstance(shear, dict) or "path" not in shear:
        return None
    return os.path.realpath(os.path.join(str(entry.get("subdir", "")), shear["path"]))


def _declared(entry):
    blind = entry.get("blind") if isinstance(entry, dict) else None
    return blind if isinstance(blind, str) else None


def name_of(blind):
    """The name of a declared blind: itself, or a record path's file stem."""
    return Path(blind).name.removesuffix(".blind.json")


def blind_of(catalogues, entry):
    """The name of the blind catalogue-config entry ``entry`` declares.

    Refuses an entry that declares none, and entries reading one shear file
    under different blinds.
    """
    blind = _declared(catalogues[entry])
    if blind is None:
        raise ValueError(
            f"{entry} declares no `blind:`; declare `blind: none` (public) or "
            "`blind: <name>` in its catalogue config entry"
        )
    path = _shear_file(catalogues[entry])
    readers = {
        name: name_of(declared) if (declared := _declared(other)) else declared
        for name, other in catalogues.items()
        if path and _shear_file(other) == path
    }
    if len(set(readers.values())) > 1:
        raise ValueError(f"{path} is read under different blinds: {readers}")
    return name_of(blind)


def entry_blind(catalogues, entry):
    """The :class:`Blind` of catalogue-config entry ``entry``: the record its
    ``blind:`` path names, or the registry's record of its blind name."""
    name, blind = blind_of(catalogues, entry), _declared(catalogues[entry])
    if blind == name:
        return open_blind(name, catalogues)
    from .data_roots import local

    path = Path(local(blind))
    if not os.access(path, os.R_OK):
        raise BlindingError(f"cannot read blind {name} at {path}")
    return Blind(name, path)


def registry(catalogues):
    """The directory a catalogue config keeps its blinds in (``paths.blinds``)."""
    return Path(os.path.expanduser(catalogues["paths"]["blinds"]))


def open_blind(name, catalogues):
    """Blind ``name`` of the catalogue config ``catalogues``; its record must exist."""
    if name == NONE.name:
        return NONE
    path = registry(catalogues) / f"{name}.blind.json"
    if not os.access(path, os.R_OK):
        raise BlindingError(
            f"cannot read blind {name} at {path}; `python -m sp_validation.blinding "
            f"init {name}` draws it, if it is meant to be new"
        )
    return Blind(name, path)


def conceal(s, blind, theory=None):
    """A copy of SACC ``s`` with ``blind``'s shift added to every row.

    The shift is t(hidden) − t(fiducial), t being ``theory`` (default
    :func:`joint`). A failure raises :class:`BlindingError` naming only the
    exception type, so no message or traceback shows the hidden point.
    """
    shift = _shift(s, blind, theory)
    out = s.copy()
    for dp, d in zip(out.data, shift):
        dp.value += float(d)
    return out


def reconceal(s, blind, tracers, theory=None):
    """Concealed SACC ``s`` with its n(z) replaced by ``tracers`` (name ->
    ``(z, nz)``) and its shift by the one those n(z) give.

    The additive shift depends on the n(z), so a new redshift calibration of a
    concealed vector moves both, in memory: the result is what concealing the
    signal with the new n(z) would have given. Keep only one of the two vectors:
    their difference scales with the hidden shift.
    """
    from . import sacc_io

    sacc_io.expect(s, blind)
    if blind.name == NONE.name:
        raise BlindingError("the vector carries no blind: change its tracers directly")
    out = s.copy()
    for name, (z, nz) in tracers.items():
        if name not in out.tracers:
            raise ValueError(f"the vector has no tracer {name}")
        out.tracers[name].z, out.tracers[name].nz = z, nz
    change = _shift(out, blind, theory) - _shift(s, blind, theory)
    for dp, d in zip(out.data, change):
        dp.value += float(d)
    return out


def _shift(s, blind, theory):
    """The shift of every row of ``s`` under ``blind``: secret."""
    import numpy as np
    from smokescreen.datavector import concealing_factor

    record, failure = blind.record(), None
    theory = theory or functools.partial(joint, fiducial=record["fiducial"])
    try:
        shift = concealing_factor(
            record["fiducial"],
            record["envelope"],
            seed=record["seed"],
            theory_fn=lambda params: theory(params, s),
        )
    except Exception as err:
        failure = type(err).__name__
    if failure:  # raised outside the except, so nothing is chained
        raise BlindingError(f"the theory failed under blind {blind.name} ({failure})")
    shift = np.asarray(shift, float)
    if shift.shape != (len(s.mean),):
        raise BlindingError(
            f"the theory returned {shift.shape[0] if shift.ndim else 0} values for "
            f"{len(s.mean)} rows"
        )
    return shift


def init(name, catalogues):
    """Draw blind ``name`` into the catalogue config's registry, once."""
    if not _NAME.fullmatch(name) or name == NONE.name:
        raise BlindingError(f"blind name {name!r}: use a-z, 0-9, - _ .")
    record = {
        "seed": secrets.token_hex(32),
        "envelope": ENVELOPE,
        "fiducial": fiducial(),
    }
    where = registry(catalogues)
    where.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = where / f"{name}.blind.json"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o440)
    except FileExistsError:
        raise BlindingError(f"blind {name} exists at {path}") from None
    with os.fdopen(fd, "w") as f:
        json.dump(record, f, indent=1)
    print(f"[blinding] drew blind {name} at {path}")
    return Blind(name, path)


# --------------------------------------------------------------------------- #
# Frozen blind reference and theory entry points
# --------------------------------------------------------------------------- #
# Frozen Planck 2018 Table 2 point used solely to compute the Smokescreen blind
# shift. Strictly separate from analysis_cosmology.json (sp_validation.theory).
_BLIND_REFERENCE = {
    "Omega_m": 0.30966,
    "Omega_b": 0.04897,
    "h": 0.6766,
    "n_s": 0.9665,
    "sigma_8": 0.8102,
    "m_nu": 0.06,
    "w0": -1.0,
    "wa": 0.0,
    "logT_AGN": 7.5,
    "A_IA": 0.0,
}


def fiducial():
    """Frozen Planck 2018 blind reference, with ``logT_AGN = 7.5`` and no IA.

    Strictly separate from ``analysis_cosmology.json``: this point exists
    solely to define the Smokescreen blind shift.
    """
    p = _BLIND_REFERENCE
    return {
        "S8": float(p["sigma_8"] * math.sqrt(p["Omega_m"] / 0.3)),
        **{
            k: float(p[k])
            for k in (
                "Omega_m",
                "Omega_b",
                "h",
                "n_s",
                "m_nu",
                "w0",
                "wa",
                "logT_AGN",
                "A_IA",
            )
        },
    }


def no_signal(params, s):
    """Zeros: the theory of a statistic with no cosmological signal (ρ/τ)."""
    import numpy as np

    return np.zeros(len(s.mean))


def joint(params, s, *, fiducial):
    """The theory of a cosmic-shear or 3x2pt vector: :func:`shear` for its shear
    rows, :func:`lenses` for galaxy-galaxy lensing, zeros for galaxy clustering."""
    import numpy as np

    from . import sacc_io

    kind = np.array([dp.data_type for dp in s.data])
    lensing = np.isin(kind, (sacc_io.CL_GE, sacc_io.GAMMA_T))
    clustering = np.isin(kind, (sacc_io.CL_GG, sacc_io.W_THETA))
    out = np.zeros(len(kind))
    for rows, theory in (
        (~lensing & ~clustering, shear),
        (lensing, functools.partial(lenses, fiducial=fiducial)),
    ):
        if rows.any():
            out[rows] = theory(params, select(s, rows))
    return out


def select(s, keep):
    """The rows ``keep`` (a mask) of ``s``, in their order, without covariance."""
    if keep.all():
        return s
    out = s.copy()
    out.covariance = None
    out.data = [dp for dp, k in zip(s.data, keep) if k]
    return out


def shear(params, s):
    """Cosmic-shear ξ± and Cℓ_EE via :func:`sp_validation.theory.shear`."""
    from . import theory

    return theory.shear(params, s)


def lenses(params, s, *, fiducial):
    """Lensing around, and clustering of, the lenses of :data:`LENSES` by CLOE JAX
    (:func:`sp_validation.cloe.predict`), in either space. Each lens bias moves with
    the cosmology to keep ``b sigma8``, which clustering measures, at its value at
    ``fiducial``."""
    from .cloe import predict

    sample = json.loads(LENSES.read_text())

    def sigma8(p):
        return p["S8"] / math.sqrt(p["Omega_m"] / 0.3)

    ratio = sigma8(fiducial) / sigma8(params)
    point = dict(params)
    for i, (bias, slope) in enumerate(zip(sample["bias"], sample["mag_slope"])):
        point |= {f"bias_{i}": bias * ratio, f"mag_slope_{i}": slope}
    return predict(point, s, magnification=True, **sample["theory"])


def cosmology(params):
    """``pyccl.Cosmology`` at ``params`` via :func:`sp_validation.theory.cosmology`."""
    from . import theory

    return theory.cosmology(params)


def main(argv=None):
    from sp_validation.data_roots import load_yaml

    parser = argparse.ArgumentParser(prog="python -m sp_validation.blinding")
    parser.add_argument("command", choices=("init",))
    parser.add_argument("blind")
    parser.add_argument("--cat-config", default=str(REPO_CAT_CONFIG))
    parser.add_argument(
        "--registry", help="draw into this directory, not the config's paths.blinds"
    )
    a = parser.parse_args(argv)
    catalogues = load_yaml(a.cat_config)
    if a.registry:
        catalogues["paths"]["blinds"] = a.registry
    init(a.blind, catalogues)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
