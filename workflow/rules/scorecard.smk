"""Patch scorecards: a stack's ShapePipe run against the release on the same tiles.

For each ``<stack>/<patch>`` in ``config["scorecard"]["score"]``: cut the
release to the patch's tiles, calibrate the stack's products there the way the
release is calibrated, measure both (blind), and write the scorecard, figures
and headline table (``sp_validation.scorecard``). Everything is parameterised
under ``config["scorecard"]``:

- ``release``: the release directory (catalogues, provenance, ``nz/``);
- ``snapshot``: the run-1 snapshot whose tile list defines the overlap cut;
- ``photometry``: the HATS catalogue of DR6 ``Z_B`` and GAaP magnitudes;
- ``tiles``: path pattern of a patch's ``tiles.txt``, with ``{patch}``;
- ``stacks``: stack name to the directory of its collected products, a
  pattern with ``{patch}`` or one directory holding every patch;
- ``work``: where patch catalogues and measurements go,
  ``<work>/<stack or release>/<patch>/``;
- ``results``: path pattern, with ``{patch}``, of the directory that receives
  ``<stack>-scorecard.json``, ``<stack>-*.png`` and ``<stack>-headline.md``;
- ``baselines``: optional further releases by name (``v2.0.0: <dir>``),
  cut and measured like ``release`` and scored against it or a stack;
- ``ccd_stars``: optional star catalogue that keeps every CCD (v2.0.0's), to
  count the listed broken-PSF CCD-exposures on each patch;
- ``epochs``: optional HATS catalogue with each object's epoch exposures and
  CCDs (v2.0.0's comprehensive), to flag release galaxies on listed CCDs;
- ``score``: what to score, ``<new>/<patch>`` against ``release`` or
  ``<new>-vs-<old>/<patch>``, where ``<new>`` is a stack or a release and
  ``<old>`` a release. ``<patch>@<n>`` is a partial patch: the ``n`` tiles
  listed in ``tiles@<n>.txt`` beside the patch's ``tiles.txt``, scored into
  ``<new>[-vs-<old>]@<n>-*`` in the patch's results;
- ``nrot``: random rotations for the pseudo-Cℓ noise (default 20);
- ``hscz``: optional, the HSC-z pilot's per-tile shapes, for the r-versus-z
  leakage test on the tiles it covers.
"""

import re

SCORECARD = config["scorecard"]
_unknown = set(SCORECARD) - {"release", "baselines", "ccd_stars", "epochs", "snapshot", "photometry", "tiles", "stacks", "work", "results", "score", "nrot", "hscz"}
if _unknown:
    raise ValueError(f"unknown scorecard keys: {sorted(_unknown)}")
SC_RELEASE = SCORECARD["release"]
SC_WORK = SCORECARD["work"]
SC_RELEASE_NAME = os.path.basename(os.path.normpath(SC_RELEASE))
SC_RELEASES = {SC_RELEASE_NAME: SC_RELEASE, **SCORECARD.get("baselines", {})}


def sc_tiles(patch):
    """A patch's tile list; ``<patch>@<n>`` reads ``tiles@<n>.txt`` beside it."""
    base, _, n = patch.partition("@")
    path = SCORECARD["tiles"].format(patch=base)
    return os.path.join(os.path.dirname(path), f"tiles@{n}.txt") if n else path


def sc_label(label):
    """``<new>[-vs-<old>][@<n>]`` of a scorecard file: (new, old, partial)."""
    label, _, n = label.partition("@")
    new, _, old = label.partition("-vs-")
    return new, old or SC_RELEASE_NAME, f"@{n}" if n else ""


rule scorecard_release_catalogue:
    """A release cut to a patch's tiles: galaxies, reserve stars and the
    calibration record (sp_validation.scorecard.catalogues old)."""
    input:
        tiles=lambda w: sc_tiles(w.patch),
    output:
        meta=f"{SC_WORK}/{{release}}/{{patch}}/meta.json",
    params:
        out=lambda w, output: os.path.dirname(output.meta),
        path=lambda w: SC_RELEASES[w.release],
        epochs=f" --epochs {SCORECARD['epochs']}" if SCORECARD.get("epochs") else "",
    wildcard_constraints:
        release="|".join(re.escape(r) for r in SC_RELEASES),
    resources:
        mem_mb=32000,
        runtime=30,
    shell:
        "python -m sp_validation.scorecard.catalogues old --tiles {input.tiles}"
        " --release {params.path} --out {params.out}{params.epochs}"


rule scorecard_stack_catalogue:
    """A stack's products on a patch, selected and calibrated the way the
    release is, with the stack's size cut (sp_validation.scorecard.catalogues
    new)."""
    input:
        tiles=lambda w: sc_tiles(w.patch),
    output:
        meta=f"{SC_WORK}/{{stack}}/{{patch}}/meta.json",
    params:
        out=lambda w, output: os.path.dirname(output.meta),
        runs=lambda w: SCORECARD["stacks"][w.stack].format(patch=w.patch.partition("@")[0]),
    wildcard_constraints:
        stack="|".join(re.escape(s) for s in SCORECARD["stacks"]),
    threads: 8
    resources:
        mem_mb=64000,
        runtime=90,
    shell:
        "python -m sp_validation.scorecard.catalogues new --tiles {input.tiles}"
        " --release {SC_RELEASE} --snapshot {SCORECARD[snapshot]}"
        " --photometry {SCORECARD[photometry]} --runs {params.runs} --out {params.out}"


rule scorecard_measure:
    """One patch catalogue's data vectors, blind: shear information, PSF-star
    residuals and ρ, the τ fit and one-point leakage, single-epoch intra-CCD
    power (sp_validation.scorecard.measure). Jackknife regions follow the
    release patch's area, so both sides of a patch share them."""
    input:
        meta=f"{SC_WORK}/{{cat}}/{{patch}}/meta.json",
        area=f"{SC_WORK}/{SC_RELEASE_NAME}/{{patch}}/meta.json",
    output:
        measured=f"{SC_WORK}/{{cat}}/{{patch}}/measured.json",
        inputs=f"{SC_WORK}/{{cat}}/{{patch}}/leakage_inputs.npz",
    params:
        cat=lambda w, input: os.path.dirname(input.meta),
        nrot=SCORECARD.get("nrot", 20),
    threads: 16
    resources:
        mem_mb=64000,
        runtime=120,
    shell:
        "OMP_NUM_THREADS={threads} NUMBA_NUM_THREADS={threads}"
        " python -m sp_validation.scorecard.measure {params.cat} --nz {SC_RELEASE}/nz"
        " --npatch-from {input.area} --out {output.measured} --threads {threads} --nrot {params.nrot}"


rule scorecard_bmodes:
    """One patch catalogue's B modes, blind: COSEBIs B_n on 1–250′ and its
    sub-ranges, pure-mode ξ_B, pseudo-Cℓ BB and EB to ℓ 4096
    (sp_validation.scorecard.measure --parts bmodes), apart from the rest so
    either can change without remeasuring the other."""
    input:
        meta=f"{SC_WORK}/{{cat}}/{{patch}}/meta.json",
        area=f"{SC_WORK}/{SC_RELEASE_NAME}/{{patch}}/meta.json",
    output:
        f"{SC_WORK}/{{cat}}/{{patch}}/bmodes.json",
    params:
        cat=lambda w, input: os.path.dirname(input.meta),
        nrot=SCORECARD.get("nrot", 20),
    threads: 16
    resources:
        mem_mb=64000,
        runtime=120,
    shell:
        "OMP_NUM_THREADS={threads} NUMBA_NUM_THREADS={threads}"
        " python -m sp_validation.scorecard.measure {params.cat} --nz {SC_RELEASE}/nz"
        " --npatch-from {input.area} --out {output} --threads {threads} --nrot {params.nrot}"
        " --parts bmodes"


def sc_cat(w, side, name):
    """``<work>/<catalogue>/<patch>[@n]/<name>`` of a scorecard's old or new side."""
    new, old, n = sc_label(w.label)
    return f"{SC_WORK}/{old if side == 'old' else new}/{w.patch}{n}/{name}"


rule scorecard_score:
    """Two catalogues side by side on one patch, with the paired view of
    matched galaxies (Δα, Δc, ΔB) and the listed CCDs; figures and the
    headline table beside it."""
    input:
        old=lambda w: sc_cat(w, "old", "measured.json"),
        new=lambda w: sc_cat(w, "new", "measured.json"),
        old_b=lambda w: sc_cat(w, "old", "bmodes.json"),
        new_b=lambda w: sc_cat(w, "new", "bmodes.json"),
    output:
        scorecard=SCORECARD["results"] + "/{label}-scorecard.json",
        headline=SCORECARD["results"] + "/{label}-headline.md",
    params:
        old=lambda w, input: os.path.dirname(input.old),
        new=lambda w, input: os.path.dirname(input.new),
        stem=lambda w, output: output.scorecard[: -len("-scorecard.json")],
        names=lambda w: "--label {} --old-label {}".format(*sc_label(w.label)[:2]),
        hscz=f" --hscz {SCORECARD['hscz']}" if SCORECARD.get("hscz") else "",
        ccd_stars=f" --ccd-stars {SCORECARD['ccd_stars']}" if SCORECARD.get("ccd_stars") else "",
        epochs=f" --epochs {SCORECARD['epochs']}" if SCORECARD.get("epochs") else "",
    wildcard_constraints:
        patch="[^/@]+",
        label="[^/]+",
    threads: 16
    resources:
        mem_mb=96000,
        runtime=180,
    shell:
        "OMP_NUM_THREADS={threads} python -m sp_validation.scorecard.score"
        " --old {params.old} --new {params.new} --old-measured {input.old}"
        " --new-measured {input.new} --old-bmodes {input.old_b} --new-bmodes {input.new_b}"
        " --out {output.scorecard} --threads {threads}{params.hscz}{params.ccd_stars}{params.epochs}"
        " && python -m sp_validation.scorecard.figures {output.scorecard}"
        " --stem {params.stem} {params.names}"


def scorecard_targets():
    """The scorecard file of each ``score`` item, in its patch's results."""
    out = []
    for item in SCORECARD["score"]:
        label, patch = item.split("/")
        patch, _, n = patch.partition("@")
        out.append(SCORECARD["results"].format(patch=patch) + f"/{label}{'@' + n if n else ''}-scorecard.json")
    return out
