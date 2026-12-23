"""Blinds, the theory a blind shifts by, and the call that conceals a SACC.

A blind is a named secret, ``<paths.blinds>/<name>.blind.json``. It is drawn
once, ``python -m sp_validation.blinding init <name>``, and never committed
(``*.blind.json`` is gitignored). The private
``git@github.com:UNIONS-WL/blinds.git`` repository is cloned on each machine to
``~/.sp_validation/blinds`` (mode 0700), the catalogue config's ``paths.blinds``.
Each catalogue entry declares ``blind: none`` (public), ``blind: <name>`` (the
registry's record) or ``blind: <path>/<name>.blind.json`` (a record shipped
with the data, as in a release; :func:`blind_of`, :func:`entry_blind`).

:func:`conceal` adds the blind's shift, t(hidden) − t(reference), to every row
of a SACC. A record is one of two schemas:

- **Posterior draw** (``"schema": 2``, what :func:`init` writes): a seed, the
  reference point and the draw (:data:`DRAW`). The hidden point is the
  reference moved by a point drawn uniformly inside the ellipsoid
  ``d^T C^-1 d <= R^2`` of the drawn parameters (:func:`hidden`), ``C`` their
  posterior covariance conditional on the other cosmological parameters
  (:func:`conditional_covariance`). The default theory is CLOE JAX
  (:func:`cloe`), parameters named as :mod:`sp_validation.cloe` names them.
  The shift is additive, as in Muir et al. (arXiv:1911.05929).
  ``"clustering": "fixed"`` leaves galaxy clustering unshifted and moves each
  lens bias to keep ``b sigma8``: the lens positions are public, so a shifted
  w(theta) set beside an unblinded one gives the hidden S8 away. Without the
  key every probe is shifted at the reference biases.
- **Envelope** (no ``schema``: the ``unions`` blind of v2.0.0): a seed, the
  envelope and the fiducial point; Smokescreen draws hidden (S8, Ωm) uniformly
  in the envelope. The default theory (:func:`joint`) is pyccl for cosmic shear and,
  in a 3x2pt vector, CLOE for galaxy-galaxy lensing at the same hidden point, with
  clustering as measured: its shear rows are shifted exactly as they are alone.

A theory is a function ``theory(params, s)``:

- ``params`` is a dict of parameters, the record's reference or hidden point.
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
#: The draw :func:`init` writes into a new record: the reference point, the
#: drawn parameters, their conditional covariance, the radius and the bounds,
#: and the settings of the CLOE theory that evaluates the shift.
DRAW = Path(__file__).parents[2] / "config" / "blinding" / "draw.json"
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class BlindingError(RuntimeError):
    """A blind cannot be opened or applied; the message carries no hidden value."""


@dataclasses.dataclass(frozen=True)
class Blind:
    """A blind's name and the path of its record; ``none`` has no record."""

    name: str
    path: Path | None = None

    def record(self):
        """The blind's record (its keys depend on its schema; see the module)."""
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

    The shift is t(hidden) − t(reference), t being ``theory`` (default: the
    record schema's, :func:`cloe` with the record's settings or :func:`joint`). A failure raises
    :class:`BlindingError` naming only the exception type, so no message or
    traceback shows the hidden point.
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

    record, failure = blind.record(), None
    try:
        if "schema" in record:
            theory = theory or functools.partial(cloe, **record["theory"])
            clustering = record.get("clustering", "shifted")
            if clustering not in ("shifted", "fixed"):
                raise ValueError("clustering must be shifted or fixed")
            point = hidden(record)
            if clustering == "fixed":
                point = hold_clustering(point, record["reference"])
            shift = theory(point, s) - theory(record["reference"], s)
            if clustering == "fixed":
                shift = np.where(_clustering_rows(s), 0.0, shift)
        else:
            from smokescreen.datavector import concealing_factor

            theory = theory or functools.partial(joint, fiducial=record["fiducial"])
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


def hold_clustering(point, reference):
    """``point`` with each lens bias rescaled to the reference's ``b sigma8``, which
    linear galaxy clustering measures."""
    from .cloe.theory import normalize_cosmology, nu_density_today

    def sigma8(p):
        c = normalize_cosmology(p)
        matter = c["omch2"] + c["ombh2"] + nu_density_today(c["m_nu"])
        return c["S8"] / math.sqrt(matter / c["h"] ** 2 / 0.3)

    ratio = sigma8(reference) / sigma8(point)
    return {n: v * ratio if n.startswith("bias_") else v for n, v in point.items()}


def shifts_clustering(blind):
    """Whether ``blind`` moves the galaxy clustering of the vectors it conceals."""
    if blind.path is None:
        return False
    record = blind.record()
    return "schema" in record and record.get("clustering", "shifted") != "fixed"


def _clustering_rows(s):
    import numpy as np

    from . import sacc_io

    kinds = (sacc_io.CL_GG, sacc_io.W_THETA)
    return np.array([dp.data_type in kinds for dp in s.data])


def init(name, catalogues, draw=DRAW):
    """Draw blind ``name`` into the catalogue config's registry, once: a fresh
    seed and the draw of the JSON file ``draw`` (:data:`DRAW`)."""
    if not _NAME.fullmatch(name) or name == NONE.name:
        raise BlindingError(f"blind name {name!r}: use a-z, 0-9, - _ .")
    config = json.loads(Path(draw).read_text())
    record = {
        "schema": SCHEMA,
        "seed": secrets.token_hex(32),
        "reference": config["reference"],
        "draw": config["draw"],
        "theory": config["theory"],
        "clustering": config["clustering"],
    }
    where = registry(catalogues)
    where.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = where / f"{name}.blind.json"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400)
    except FileExistsError:
        raise BlindingError(f"blind {name} exists at {path}") from None
    with os.fdopen(fd, "w") as f:
        json.dump(record, f, indent=1)
    print(f"[blinding] drew blind {name} at {path}")
    return Blind(name, path)


# --------------------------------------------------------------------------- #
# The posterior draw
# --------------------------------------------------------------------------- #
SCHEMA = 2


def conditional_covariance(cov, names, drawn):
    """The covariance of parameters ``drawn`` with every other parameter of
    ``cov`` (over ``names``) held fixed: the inverse of the ``drawn`` block of
    the precision matrix."""
    import numpy as np

    idx = [list(names).index(n) for n in drawn]
    precision = np.linalg.inv(np.asarray(cov, float))
    return np.linalg.inv(precision[np.ix_(idx, idx)])


def offsets(seed, covariance, radius, n=None):
    """Points uniform inside the ellipsoid ``d^T C^-1 d <= radius^2``, a
    deterministic stream from ``seed`` (a hex string or an int): one point, or
    the first ``n`` as rows. Each point is the first k coordinates of a point
    uniform on the unit sphere in k + 2 dimensions (uniform in the k-ball),
    so the stream's first points do not depend on ``n``."""
    import numpy as np

    rng = np.random.default_rng(int(seed, 16) if isinstance(seed, str) else seed)
    chol = np.linalg.cholesky(np.asarray(covariance, float))
    k = len(chol)
    g = rng.standard_normal((n or 1, k + 2))
    d = radius * (g / np.linalg.norm(g, axis=1, keepdims=True))[:, :k] @ chol.T
    return d if n else d[0]


def hidden(record, tries=1000):
    """The hidden point of a posterior-draw record: the reference moved by the
    first of the seed's offsets (:func:`offsets`) that keeps the drawn
    parameters inside the record's bounds and the point inside the CLOE
    emulator's training box (:func:`in_emulator_box`)."""
    import numpy as np

    draw = record["draw"]
    names, bounds = draw["parameters"], draw.get("bounds", {})
    for d in offsets(record["seed"], draw["covariance"], draw["radius"], n=tries):
        point = dict(record["reference"])
        point.update({n: point[n] + float(x) for n, x in zip(names, d)})
        inside = all(
            bounds.get(n, (-np.inf, np.inf))[0]
            <= point[n]
            <= bounds.get(n, (-np.inf, np.inf))[1]
            for n in names
        )
        if inside and in_emulator_box(point):
            return point
    raise BlindingError(f"no offset inside the bounds in {tries} tries")


def in_emulator_box(point):
    """Whether cosmology ``point`` (CLOE names, ``S8`` or ``logA``) lies inside
    the training box of the CosmoPower-JAX emulator :func:`cloe` evaluates."""
    from .cloe import in_emulator_box as _cloe_in_box

    return _cloe_in_box(point)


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


def cloe(params, s, **settings):
    """CLOE JAX predictions for every row of ``s``
    (:func:`sp_validation.cloe.predict`): ξ± at each row's θ, COSEBIs E_n on
    each row's scale cut, Cℓ_EE and, for 3×2pt, Cℓ of galaxy density and
    galaxy–shear through each row's bandpower window; zeros for the B modes
    and ρ/τ. Parameters the vector does not read are ignored; galaxy biases
    are those of ``params`` (plain additive blinding at the reference bias),
    with magnification when ``params`` carries its slopes. ``settings`` go to
    :func:`~sp_validation.cloe.predict`; a record pins them, so every birth
    under one blind is shifted by the same theory. Real-space rows are the flat-sky
    transform at each angle unless the record says otherwise.
    """
    from .cloe import predict

    settings = {"xi_operator": "hankel", **settings}
    magnification = any(k.startswith("mag_slope_") for k in params)
    return predict(params, s, magnification=magnification, **settings)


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

    sample = json.loads(DRAW.read_text())

    def sigma8(p):
        return p["S8"] / math.sqrt(p["Omega_m"] / 0.3)

    ratio = sigma8(fiducial) / sigma8(params)
    point = dict(params)
    for name, value in sample["reference"].items():
        if name.startswith("bias_"):
            point[name] = value * ratio
        elif name.startswith("mag_slope_"):
            point[name] = value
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
