"""CLI entry point: run a single config-driven 3x2pt forecast.

    python src/main.py --config configs/fiducial.yaml --out results/<universe>/<id>

Loads the YAML config, runs the pyccl Fisher forecast, and writes
forecast.json + summary.md (and a tomographic-setup plot if matplotlib is
available) into the output directory.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from forecast import run_forecast, write_outputs
from nz import load_nz

from config import load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="UNIONS x SPHEREx config-driven 3x2pt forecast"
    )
    p.add_argument("--config", required=True, help="Path to a forecast YAML config")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--no-plot", action="store_true", help="Skip the setup plot")
    p.add_argument(
        "--realspace",
        action="store_true",
        help="Also run the real-space (configuration-space) Fisher path "
        "and write forecast_realspace.json (constitution Desired State #5)",
    )
    return p.parse_args()


def make_setup_plot(cfg, out_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib-unions"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    src = load_nz(cfg.source.nz_file)
    lens = load_nz(cfg.lens.nz_file)
    fig, (ax_l, ax_s) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for b in lens.bins:
        ax_l.fill_between(lens.z, [v * b.frac for v in b.nz], alpha=0.4, label=b.name)
    ax_l.set_ylabel("lens n(z) x frac")
    ax_l.set_title(f"{cfg.name}: lens ({lens.label})")
    ax_l.legend(fontsize=7, ncol=2, frameon=False)
    for b in src.bins:
        ax_s.fill_between(src.z, [v * b.frac for v in b.nz], alpha=0.4, label=b.name)
    ax_s.set_ylabel("source n(z) x frac")
    ax_s.set_xlabel("redshift z")
    ax_s.set_xlim(0, 1.8)
    ax_s.set_title(f"source ({src.label})")
    ax_s.legend(fontsize=7, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    out_dir = Path(args.out)
    result = run_forecast(cfg)
    write_outputs(result, out_dir)
    if not args.no_plot:
        try:
            make_setup_plot(cfg, out_dir / "tomography_setup.png")
        except Exception as exc:  # noqa: BLE001 - plotting is best-effort
            print(f"[warn] setup plot skipped: {exc}")
    print(f"wrote forecast for '{cfg.name}' to {out_dir}")
    s = result["sigmas"]
    print("  " + "  ".join(f"sigma({k})={v:.4g}" for k, v in s.items()))
    if result["fom_w0_wa"]:
        print(f"  w0-wa FoM = {result['fom_w0_wa']:.4g}")

    if args.realspace:
        from realspace import run_realspace_forecast
        from realspace import write_outputs as write_realspace

        rs = run_realspace_forecast(cfg)
        write_realspace(rs, out_dir)
        rss = rs["sigmas"]
        print(
            "  [real-space] " + "  ".join(f"sigma({k})={v:.4g}" for k, v in rss.items())
        )
        # Pure cut-translation cost vs the in-module harmonic-Gaussian reference
        # (same fine ell grid + Gaussian covariance, cut in ell_max vs theta_min).
        r = rs["real_over_harmonic"].get("S8")
        if r:
            print(
                f"  [real-space] sigma(S8) real/harmonic = {r:.3f} "
                f"({(r - 1.0) * 100:+.1f}%)  vs same-grid Gaussian reference"
            )


if __name__ == "__main__":
    main()
