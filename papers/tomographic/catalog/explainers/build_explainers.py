#!/usr/bin/env python3
"""Build self-contained, strictly-blinded interactive HTML explainers for UNIONS.

Pure Python standard library: zero external dependencies required at build time.
Each output embeds its CSS, JS, and verified JSON dataset directly so every page
works offline, inside Shuttle's sandboxed reader, and on https://unions-wl.github.io/.

Usage:
  python build_explainers.py --out-dir _build
  python build_explainers.py --only chromatic_megacam --data-file data/chromatic_megacam.json --out out.html
  python build_explainers.py --emit-data chromatic_megacam --data-dir data --out out.json
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
import sys
from pathlib import Path

EXPLAINERS = [
    {
        "slug": "chromatic_megacam",
        "nav": "1. Chromatic PSF",
        "title": "Blue Stars, Red Stars, and the MegaCam Telescope",
        "short": "Chromatic optics, Maunakea DCR, and the 4000 Å break",
        "filename": "chromatic_megacam.html",
    },
    {
        "slug": "jax_pixel_psf",
        "nav": "2. Pixel JAX PSF",
        "title": "Breaking Through PSFEx's Wall with Non-Affine Pixel-Level JAX PSF",
        "short": "Zero-PSFEx 40-CCD non-affine pixel model at 0.87 s/exp on H100",
        "filename": "jax_pixel_psf.html",
    },
    {
        "slug": "star_split_bmodes",
        "nav": "3. Star-Split B-Modes",
        "title": "Finite-Star B-Modes and 50/50 Star-Split Cancellation",
        "short": "Cancelling PSF-fit noise in E and B via e_A × e_B at 0.084% variance cost",
        "filename": "star_split_bmodes.html",
    },
    {
        "slug": "pixels_to_3x2pt",
        "nav": "4. Pixels to 3×2pt",
        "title": "From Real Pixels to Unbiased 3×2pt Cosmology",
        "short": "Seeing-driven blending, Balrog, score weighting, and 200-draw SBC",
        "filename": "pixels_to_3x2pt.html",
    },
]

HERE = Path(__file__).resolve().parent


def build_topbar(active_slug: str) -> str:
    links = [
        f'<a href="index.html" class="{"active" if active_slug == "index" else ""}">Overview</a>'
    ]
    for item in EXPLAINERS:
        cls = "active" if item["slug"] == active_slug else ""
        links.append(
            f'<a href="{item["filename"]}" class="{cls}">{html.escape(item["nav"])}</a>'
        )
    return (
        '<header class="topbar"><div class="topbar-inner">'
        '<a class="brand" href="index.html"><span class="dot"></span>UNIONS Weak Lensing: Visual Explainers</a>'
        f'<nav class="nav-links" aria-label="Explainers">{"".join(links)}</nav>'
        "</div></header>"
    )


def render_page(slug: str, data_obj: dict, src_dir: Path) -> str:
    css = (src_dir / "shared.css").read_text(encoding="utf-8")
    shared_js = (src_dir / "shared.js").read_text(encoding="utf-8")
    body_tpl = (src_dir / f"{slug}.html").read_text(encoding="utf-8")

    title = "UNIONS Weak Lensing — Interactive Visual Science Explainers"
    for item in EXPLAINERS:
        if item["slug"] == slug:
            title = f"{item['title']} — UNIONS Weak Lensing"
            break

    # Safe inline JSON embedding (escape </script> sequences)
    json_payload = json.dumps(data_obj, separators=(",", ":")).replace("</", "<\\/")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>{html.escape(title)}</title>
<style>
{css}
</style>
</head>
<body>
{build_topbar(slug)}
<main class="page">
{body_tpl}
</main>
<script>
window.__DATA__ = {json_payload};
</script>
<script>
{shared_js}
</script>
<script>
if (typeof window.__INIT_EXPLAINER__ === "function") {{
  window.__INIT_EXPLAINER__(window.__DATA__);
}}
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=HERE / "data",
        help="Directory with verified JSON summaries",
    )
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=HERE / "src",
        help="Directory with HTML/CSS/JS templates",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory when building all explainers + index",
    )
    parser.add_argument(
        "--only",
        choices=[e["slug"] for e in EXPLAINERS] + ["index"],
        help="Build a single target",
    )
    parser.add_argument(
        "--data-file", type=Path, help="Explicit JSON data file when using --only"
    )
    parser.add_argument(
        "--emit-data",
        choices=[e["slug"] for e in EXPLAINERS],
        help="Copy a verified data JSON to --out",
    )
    parser.add_argument(
        "--out", type=Path, help="Output path when using --only or --emit-data"
    )
    args = parser.parse_args()

    if args.emit_data:
        if not args.out:
            parser.error("--emit-data requires --out")
        src = args.data_dir / f"{args.emit_data}.json"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, args.out)
        print(f"Emitted {args.out} from {src}")
        return 0

    if args.only:
        if not args.out:
            parser.error("--only requires --out")
        if args.only == "index":
            data_obj = {}
        else:
            df = args.data_file or (args.data_dir / f"{args.only}.json")
            data_obj = json.loads(df.read_text(encoding="utf-8"))
        html_out = render_page(args.only, data_obj, args.src_dir)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(html_out, encoding="utf-8")
        print(f"Built {args.out} ({args.out.stat().st_size / 1024:.1f} KiB)")
        return 0

    out_dir = args.out_dir or (HERE / "_build")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_data = {}
    for item in EXPLAINERS:
        slug = item["slug"]
        data_obj = json.loads(
            (args.data_dir / f"{slug}.json").read_text(encoding="utf-8")
        )
        all_data[slug] = data_obj
        out_path = out_dir / item["filename"]
        out_path.write_text(render_page(slug, data_obj, args.src_dir), encoding="utf-8")
        print(f"Built {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)")

    index_path = out_dir / "index.html"
    index_path.write_text(render_page("index", {}, args.src_dir), encoding="utf-8")
    print(f"Built {index_path} ({index_path.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
