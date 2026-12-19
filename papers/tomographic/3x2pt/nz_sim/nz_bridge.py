"""Adapter connecting nz_sim correlated catalogues to papers/tomographic/3x2pt/nz/.

Converts the dict bundle emitted by ``catalogues.generate_correlated_catalogues``
into the exact catalogue-agnostic schema of ``nz.run_joint_nz_calibration``
(developed in sibling thread ``unions/3x2pt/joint-3x2pt-nz-calibration``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import InjectionSpec, SimConfig


def to_joint_nz_inputs(
    cat_bundle: dict[str, Any],
    cfg: SimConfig,
    inj: InjectionSpec,
    *,
    pass_true_magnification: bool = False,
) -> dict[str, Any]:
    """Convert a simulated catalogue bundle into ``nz.run_joint_nz_calibration`` inputs.

    Returns a dict with keys ``sources``, ``calibrators``, ``lenses``, ``references``
    matching ``papers/tomographic/3x2pt/nz/schema.py``.
    """
    src = cat_bundle["sources"]
    lns = cat_bundle["lenses"]
    cal = cat_bundle["spec_cal_sources"]
    ref = cat_bundle["desi_ref"]
    ran = cat_bundle["desi_ran"]

    # Magnification slope c = 5*s - 2 = 2*(alpha - 1)
    src_s = inj.source_mag_slope if pass_true_magnification else 0.4
    lens_s = inj.lens_mag_slopes if pass_true_magnification else (0.4,) * len(cfg.lens_bias)
    ref_s = inj.ref_mag_slope if pass_true_magnification else 0.4

    sources_dict: dict[str, Any] = dict(
        ra=src["ra"],
        dec=src["dec"],
        w=src["w"],
        photoz=src["z_phot"],
        mag=src["mag"],
        mag_err=src["mag_err"],
        bin=(src["bin"].astype(np.int32) + 1),  # 1-based per nz/schema.py
        mag_c=np.full(cfg.n_source_bins, 5.0 * src_s - 2.0, dtype=np.float64),
    )

    calibrators_dict: dict[str, Any] = dict(
        z=cal["z_spec"],
        photoz=cal["z_phot"],
        mag=cal["mag"],
        w=cal["w"],
    )

    lenses_dict: dict[str, Any] = dict(
        ra=lns["ra"],
        dec=lns["dec"],
        w=lns["w"],
        z_phot=lns["z_phot"],
        bin=(lns["bin"].astype(np.int32) + 1),  # 1-based per nz/schema.py
        region=lns["region"],
        sigma_z=np.full(len(lns["ra"]), 0.030, dtype=np.float32) * (1.0 + lns["z_phot"]),
        mag_c=np.array([5.0 * s - 2.0 for s in lens_s], dtype=np.float64),
    )

    tracer_specs = [
        ("BGS", 0, np.round(np.arange(0.04, 0.4001, 0.02), 5)),
        ("LRG", 1, np.round(np.arange(0.40, 1.0001, 0.02), 5)),
        ("ELG", 2, np.round(np.arange(1.00, 1.6001, 0.05), 5)),
        ("QSO", 3, np.round(np.arange(1.60, 1.9001, 0.05), 5)),
    ]
    references: list[dict[str, Any]] = []
    for name, tid, z_edges in tracer_specs:
        md = ref["tracer_id"] == tid
        mr = ran["tracer_id"] == tid
        if int(np.sum(md)) < 100 or int(np.sum(mr)) < 200:
            continue
        references.append(
            dict(
                name=name,
                ra=ref["ra"][md],
                dec=ref["dec"][md],
                z=ref["z"][md],
                w=ref["w"][md],
                ran_ra=ran["ra"][mr],
                ran_dec=ran["dec"][mr],
                ran_z=ran["z"][mr],
                ran_w=ran["w"][mr],
                z_edges=z_edges,
                nominal_range=(float(z_edges[0]), float(z_edges[-1])),
                mag_c=float(5.0 * ref_s - 2.0),
            )
        )

    return dict(
        sources=sources_dict,
        calibrators=calibrators_dict,
        lenses=lenses_dict,
        references=references,
    )
