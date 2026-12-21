# UNIONS Weak-Lensing Visual Science Explainers

Four self-contained, strictly-blinded interactive HTML laboratories explaining the physical mechanisms discovered and solved across UNIONS weak lensing:

1. **Blue Stars, Red Stars, and the MegaCam Telescope** (`chromatic_megacam.html`): interactive Blue vs Red star and East vs West 40-CCD focal-plane optical-asymmetry / Maunakea DCR / seeing-dilution lab, paired with 716-exposure (193,528-star) 40-CCD maps, 180°-rotated North/South 2D pixel dipole stacks, 2017/2020/2024 blind LOPO proof, and an interactive 4000 Å break redshift explorer.
2. **Breaking Through PSFEx's Wall with Non-Affine Pixel-Level JAX PSF** (`jax_pixel_psf.html`): interactive simulators of below-0.60″ non-affine coma/trefoil breakdown, data-Poisson pixel shrinkage, and brighter-fatter `F → 0` overshoot, backed by 716-exposure seeing-stratified benchmarks, 0.87 s/exp H100 timing, and the 423-tile (6.08M-galaxy) `stack-5` real-sky validation.
3. **Finite-Star B-Modes and 50/50 Star-Split Cancellation** (`star_split_bmodes.html`): interactive 50/50 KD-tree star-split CCD simulator showing why finite stars stamp equal E- and B-mode noise and how `e_A × e_B` cancels it identically, backed by 106.1 deg² (6.52M galaxies), the `+44.1%` spin-2 fourth-moment `dM₄_PSF` lockstep discovery, and the 569 deg² multi-epoch irreducibility ladder.
4. **From Real Pixels to Unbiased 3×2pt Cosmology** (`pixels_to_3x2pt.html`): interactive galaxy blending and real-sky Balrog aperture lab (400-tile 7.7σ seeing trend, close neighbours within 1.5″), optimal radial score weighting (`e_score`, 1.36× shear information), and the 300 twin-mock chains plus 200-draw 34-parameter posterior SBC calibration dashboard.

## Rebuilding locally

`build_explainers.py` uses only the Python standard library and writes completely self-contained offline HTML pages (inline CSS, JS, and verified JSON data; zero external network requests; `noindex, nofollow` robots metadata):

```bash
python papers/tomographic/catalog/explainers/build_explainers.py --out-dir _build/explainers
```

To refresh the compact verified JSON summaries under `data/` from cluster benchmark JSONs:

```bash
python papers/tomographic/catalog/explainers/extract_explainer_data.py \
  --raw-dir <cluster-json-dir> --pando-dir ~/pando --out-dir papers/tomographic/catalog/explainers/data
```

## ASTRA 0.1 and Lightcone site integration

`astra.yaml` in this folder declares all four verified data summaries, all four interactive HTML explainers, the index page, and four evidence-backed findings.

To mount this sub-analysis into the catalogue paper spec (`papers/tomographic/catalog/astra.yaml`):

```yaml
analyses:
  explainers:
    path: explainers
```

To publish automatically to `https://unions-wl.github.io/explainers/` from `UNIONS-WL/unions-wl.github.io` (`tools/lightcone/build.sbatch`):

```bash
python3 "$SPV/papers/tomographic/catalog/explainers/build_explainers.py" \
  --out-dir "$BUILD/explainers"
```

and add `explainers` to the `rsync` loop in `build.sbatch` plus a card in `tools/lightcone/index.template.html` linking to `explainers/index.html`.

## Verification

Run unit tests covering deterministic builds, JSON provenance, strict blinding, and zero external fetches:

```bash
pytest papers/tomographic/catalog/explainers/tests/test_explainers.py
```
