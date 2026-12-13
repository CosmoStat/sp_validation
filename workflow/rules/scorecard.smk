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
- ``score``: the ``<stack>/<patch>`` pairs to score;
- ``nrot``: random rotations for the pseudo-Cℓ noise (default 20);
- ``hscz``: optional, the HSC-z pilot's per-tile shapes, for the r-versus-z
  leakage test on the tiles it covers.
"""

SCORECARD = config["scorecard"]
_unknown = set(SCORECARD) - {"release", "snapshot", "photometry", "tiles", "stacks", "work", "results", "score", "nrot", "hscz"}
if _unknown:
    raise ValueError(f"unknown scorecard keys: {sorted(_unknown)}")
SC_RELEASE = SCORECARD["release"]
SC_WORK = SCORECARD["work"]
SC_RELEASE_NAME = os.path.basename(os.path.normpath(SC_RELEASE))


rule scorecard_release_catalogue:
    """The release cut to a patch's tiles: galaxies, reserve stars and the
    calibration record (sp_validation.scorecard.catalogues old)."""
    input:
        tiles=lambda w: SCORECARD["tiles"].format(patch=w.patch),
    output:
        meta=f"{SC_WORK}/{SC_RELEASE_NAME}/{{patch}}/meta.json",
    params:
        out=lambda w, output: os.path.dirname(output.meta),
    resources:
        mem_mb=32000,
        runtime=30,
    shell:
        "python -m sp_validation.scorecard.catalogues old --tiles {input.tiles}"
        " --release {SC_RELEASE} --out {params.out}"


rule scorecard_stack_catalogue:
    """A stack's products on a patch, selected and calibrated the way the
    release is, with the stack's size cut (sp_validation.scorecard.catalogues
    new)."""
    input:
        tiles=lambda w: SCORECARD["tiles"].format(patch=w.patch),
    output:
        meta=f"{SC_WORK}/{{stack}}/{{patch}}/meta.json",
    params:
        out=lambda w, output: os.path.dirname(output.meta),
        runs=lambda w: SCORECARD["stacks"][w.stack].format(patch=w.patch),
    wildcard_constraints:
        stack="|".join(SCORECARD["stacks"]),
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
    residuals and ρ, the τ fit and one-point leakage, B modes
    (sp_validation.scorecard.measure). Jackknife regions follow the release
    patch's area, so both sides of a patch share them."""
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


rule scorecard_score:
    """The release and a stack side by side on one patch, with the paired
    view of matched galaxies (Δα, Δc, ΔB); figures and the headline table
    beside it."""
    input:
        old=f"{SC_WORK}/{SC_RELEASE_NAME}/{{patch}}/measured.json",
        new=f"{SC_WORK}/{{stack}}/{{patch}}/measured.json",
    output:
        scorecard=SCORECARD["results"] + "/{stack}-scorecard.json",
        headline=SCORECARD["results"] + "/{stack}-headline.md",
    params:
        old=lambda w, input: os.path.dirname(input.old),
        new=lambda w, input: os.path.dirname(input.new),
        stem=lambda w, output: output.scorecard[: -len("-scorecard.json")],
        hscz=f" --hscz {SCORECARD['hscz']}" if SCORECARD.get("hscz") else "",
    wildcard_constraints:
        stack="|".join(SCORECARD["stacks"]),
    threads: 16
    resources:
        mem_mb=64000,
        runtime=60,
    shell:
        "OMP_NUM_THREADS={threads} python -m sp_validation.scorecard.score"
        " --old {params.old} --new {params.new} --old-measured {input.old}"
        " --new-measured {input.new} --out {output.scorecard} --threads {threads}{params.hscz}"
        " && python -m sp_validation.scorecard.figures {output.scorecard}"
        " --stem {params.stem} --label {wildcards.stack}"


def scorecard_targets():
    out = []
    for item in SCORECARD["score"]:
        stack, patch = item.split("/")
        out.append(SCORECARD["results"].format(patch=patch) + f"/{stack}-scorecard.json")
    return out
