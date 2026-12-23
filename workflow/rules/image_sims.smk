"""End-to-end image-simulation orchestration: twin generation -> ShapePipe -> m(z).

Three entry points under ``config["image_sims"]``:
1. End-to-end (``generate:`` set): ``narcissus`` (``sp_validation.image_sims.generate``) + ``swarp`` -> ``sp run`` -> ``im_mbias``.
2. Pre-built tiles (``sims_dir:`` only): ``sp run`` -> ``im_mbias``.
3. Pre-merged catalogues (``catalogues:`` set): HDF5 or HATS -> ``im_mbias``.

Local roots in ``config/data_roots.yaml`` add zero staging rules; ``vos:``
fallbacks or custom ``generate.stage:`` fields self-stage once on the login node
via ``localrule``s so compute rules only ever see local paths.
"""

import os
import shlex
import shutil

import yaml

SPV_REPO = str(common.REPO_ROOT)
_RAW_IMSIM = dict(config["image_sims"])
for _cli_key in (
    "output_dir", "sims_dir", "num", "universe", "decisions", "generate", "response_estimator"
):
    if _cli_key in config:
        _RAW_IMSIM[_cli_key] = config[_cli_key]
if isinstance(_RAW_IMSIM.get("decisions"), str):
    _RAW_IMSIM["decisions"] = dict(
        pair.split("=", 1) for pair in _RAW_IMSIM["decisions"].split(",") if pair
    )
if _RAW_IMSIM.get("generate") in (True, "true", "True"):
    _RAW_IMSIM["generate"] = {}
elif _RAW_IMSIM.get("generate") in (False, "false", "False"):
    _RAW_IMSIM["generate"] = None
IMSIM = common._data_roots.expand(_RAW_IMSIM)

with open(os.path.join(SPV_REPO, "workflow", "image_sims", "config.yaml")) as _fh:
    _ALLOWED_KEYS = set(yaml.safe_load(_fh)["image_sims"]) | {"output_dir", "sims_dir", "num"}
if _unknown := sorted(set(IMSIM) - _ALLOWED_KEYS):
    raise ValueError(f"image_sims: unknown config key(s) {_unknown} (allowed: {sorted(_ALLOWED_KEYS)})")
if _missing := sorted({"output_dir", "sims_dir", "num"} - set(IMSIM)):
    raise ValueError(f"image_sims: missing required key(s) {_missing} (see workflow/image_sims/examples/)")

_ASTRA_OPTIONS = os.path.join(
    SPV_REPO, "papers", "tomographic", "catalog", "analyses", "shear_calibration", "options.yaml"
)
_ASTRA_RESOLVED, _ = common._astra_options.resolve_section(
    "catalog.shear_calibration",
    _ASTRA_OPTIONS,
    universe=IMSIM["universe"],
    overrides=IMSIM["decisions"] or None,
)
_ASTRA_RESOLVED = common._data_roots.expand(_ASTRA_RESOLVED)

# The response m is measured with is the catalogue's, so it follows the
# catalogue analysis' response_estimator decision.
RESPONSE_ESTIMATOR = common._astra_options.resolve_section(
    "catalog.catalogue",
    os.path.join(
        SPV_REPO, "papers", "tomographic", "catalog", "analyses", "catalogue", "options.yaml"
    ),
    universe=IMSIM["universe"],
    overrides=(
        {"response_estimator": IMSIM["response_estimator"]}
        if IMSIM["response_estimator"]
        else None
    ),
)[0]["response_estimator"]

_TOP_ASTRA_KEYS = ("layout", "psf_model", "weight_table")
for _k in _TOP_ASTRA_KEYS:
    if IMSIM[_k] is None and _k in _ASTRA_RESOLVED:
        IMSIM[_k] = _ASTRA_RESOLVED[_k]
if IMSIM["generate"] is not None:
    _gen_defaults = {k: v for k, v in _ASTRA_RESOLVED.items() if k not in _TOP_ASTRA_KEYS}
    if IMSIM["layout"] != "grid":
        _gen_defaults.pop("grid_spacing_arcsec", None)
    if IMSIM["psf_model"] == "fake":
        _gen_defaults.pop("star_population", None)
    _user_stars = IMSIM["generate"].get("star_population")
    IMSIM["generate"] = common._astra_options.deep_merge(_gen_defaults, IMSIM["generate"])
    if isinstance(_user_stars, dict) and "catalogue" in _user_stars and "catalogues" not in _user_stars:
        IMSIM["generate"]["star_population"].pop("catalogues", None)
        if "tile_density_per_deg2" not in _user_stars:
            IMSIM["generate"]["star_population"].pop("tile_density_per_deg2", None)
    if IMSIM["generate"].get("star_population") is None:
        IMSIM["generate"].pop("star_population", None)

SIF = common.resolve_container(IMSIM["sif"])
OUTPUT_DIR, SIMS_DIR, NUM = IMSIM["output_dir"], IMSIM["sims_dir"], str(IMSIM["num"])
LAYOUT = IMSIM["layout"]
_SUFFIX = f"_{LAYOUT}_{NUM}" if LAYOUT and LAYOUT != "none" else f"_{NUM}"
SIM_BASES = list(IMSIM["branches"])
SIMS = [f"{base}{_SUFFIX}" for base in SIM_BASES]
MANIFEST = f"{OUTPUT_DIR}/manifest.yaml"
BUILD_MANIFEST = f"{SPV_REPO}/workflow/scripts/im_build_manifest.py"

GENERATE = IMSIM["generate"]
GENERATE_THREADS = int(IMSIM["generate_threads"])
CATALOGUES = IMSIM["catalogues"]
SP_PROFILE, SP_ARGS, PSF_MODEL = IMSIM["sp_profile"], IMSIM["sp_args"], IMSIM["psf_model"]
TILE_IDS = list(IMSIM["tile_ids"]) if IMSIM["tile_ids"] is not None else None


def _discover_shapepipe_repo(configured):
    if configured or (configured := os.environ.get("SHAPEPIPE_REPO")):
        return configured
    if sp_bin := shutil.which("sp"):
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(sp_bin))))
        if os.path.isfile(os.path.join(repo, "workflow", "bin", "sp")):
            return repo
    return None


SHAPEPIPE_REPO = _discover_shapepipe_repo(IMSIM["shapepipe_repo"])
PSF_DICT = IMSIM["psf_dict"] or (
    f"{SIMS_DIR}/psf_dict_{LAYOUT if LAYOUT and LAYOUT != 'none' else 'sim'}_{NUM}.pickle"
    if GENERATE is not None
    else None
)
if CATALOGUES is None:
    if not SHAPEPIPE_REPO:
        raise ValueError(
            "image_sims: set 'shapepipe_repo' (or export SHAPEPIPE_REPO / put "
            "'sp' on PATH) to run ShapePipe, or set 'catalogues' for pre-merged HDF5/HATS"
        )
    if PSF_MODEL == "fake" and not PSF_DICT:
        raise ValueError("image_sims: 'psf_dict' is required for psf_model='fake' on pre-built images")

SHAPE = IMSIM["shape"]
MASK_CONFIG, MASK_PER_IMAGE = IMSIM["mask_config"], IMSIM["mask_config_per_image"]
Z_BIN_EDGES = [float(e) for e in IMSIM["z_bin_edges"]] if IMSIM["z_bin_edges"] is not None else None
Z_BIN_IDS = list(range(1, len(Z_BIN_EDGES))) if Z_BIN_EDGES is not None else []
Z_MATCH, Z_MATCH_RADIUS = IMSIM["z_match"], float(IMSIM["z_match_radius_arcsec"])
TRUTH_CATALOGUE = IMSIM["truth_catalogue"]
STARS_CATALOGUE = IMSIM["stars_catalogue"]
STAR_MASK = IMSIM["star_mask"] or "none"
_HAS_GEN_STARS = GENERATE is not None and "star_population" in GENERATE


def _plan_vos(sections):
    """Rewrite ``vos:`` URIs to local cache paths and deduplicate covered children."""
    raw, section_uris = {}, {}

    def walk(node, key, seen):
        if isinstance(node, str) and node.startswith("vos:"):
            if any(ch in node for ch in "*?["):
                parent, pat = node.rsplit("/", 1)
                uri, is_dir, local = parent.rstrip("/"), True, f"{common._data_roots.cache_path(parent)}/{pat}"
            else:
                uri = node.rstrip("/")
                is_dir = not bool(os.path.splitext(uri)[1])
                local = str(common._data_roots.cache_path(uri))
            prev = raw.get(uri)
            raw[uri] = (prev[0] if prev else key, is_dir or (prev[1] if prev else False))
            seen.add(uri)
            return local
        if isinstance(node, dict):
            return {k: walk(v, k, seen) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v, key, seen) for v in node]
        return node

    local_sections = {name: walk(val, name, section_uris.setdefault(name, set())) for name, val in sections.items()}
    staged_dirs = {u for u, (_, is_dir) in raw.items() if is_dir}
    owner = lambda u: next((d for d in staged_dirs if d != u and u.startswith(d + "/")), u)

    staged, used_tags = {}, set()
    for uri, (tag, is_dir) in raw.items():
        if owner(uri) != uri:
            continue
        base, n = tag, 1
        while tag in used_tags:
            n += 1
            tag = f"{base}_{n}"
        used_tags.add(tag)
        target = str(common._data_roots.cache_path(uri))
        staged[uri] = (tag, f"{target}.complete" if is_dir else target)

    sentinels = {name: sorted({staged[owner(u)][1] for u in uris}) for name, uris in section_uris.items()}
    return local_sections, staged, sentinels


# Separate campaign_dir + stage (handled by im_stage_field) before planning VOS.
_FIELD_STAGE, _gen_for_vos, _local_campaign = None, None, None
if GENERATE is not None:
    _gen_for_vos = dict(GENERATE)
    _raw_campaign = _gen_for_vos.pop("campaign_dir")
    _stage_cfg = _gen_for_vos.pop("stage", None)
    if _raw_campaign.startswith("vos:"):
        _local_campaign = str(common._data_roots.cache_path(_raw_campaign))
        _FIELD_STAGE = (_local_campaign, f"--tiles-uri {shlex.quote(_raw_campaign.rstrip('/') + '/tiles.txt')}")
    else:
        _local_campaign = _raw_campaign
        if _stage_cfg is not None:
            _args = (
                "--tiles " + " ".join(shlex.quote(str(t)) for t in _stage_cfg["tiles"])
                if "tiles" in _stage_cfg
                else f"--seed {shlex.quote(str(_stage_cfg['seed']))} "
                f"--n {int(_stage_cfg['n'])} --manifest {shlex.quote(str(_stage_cfg['manifest']))}"
            )
            _FIELD_STAGE = (_local_campaign, _args)

_raw_skills_cat = (
    (IMSIM["skills_catalogue"] or (GENERATE.get("skills") if GENERATE is not None else None))
    if Z_BIN_IDS
    else None
)
_local_cfg, _VOS_STAGE, _STAGE_INPUTS = _plan_vos(
    {"weight_table": IMSIM["weight_table"], "generate": _gen_for_vos, "skills": _raw_skills_cat}
)
WEIGHT_TABLE, SKILLS_CATALOGUE = _local_cfg["weight_table"], _local_cfg["skills"]
_GEN_STAGE_INPUTS = list(_STAGE_INPUTS["generate"]) + ([f"{_FIELD_STAGE[0]}/READY.json"] if _FIELD_STAGE else [])

_SUMS_MAP = {b: f"{OUTPUT_DIR}/{s}/response_sums_{SHAPE}.npz" for b, s in zip(SIM_BASES, SIMS)}
_ZBIN_MAP = {
    b: {k: f"{OUTPUT_DIR}/{s}/response_sums_{SHAPE}_zbin{k}.npz" for k in Z_BIN_IDS}
    for b, s in zip(SIM_BASES, SIMS)
} if Z_BIN_IDS else None
_MATCH_MAP = {b: f"{OUTPUT_DIR}/{s}/truth_match_{SHAPE}.yaml" for b, s in zip(SIM_BASES, SIMS)} if Z_BIN_IDS else None


def _catalogue_path(sim):
    return CATALOGUES.format(sim=sim) if CATALOGUES else f"{OUTPUT_DIR}/{sim}/sp_products/final_cat_{sim}.hdf5"


def _truth_path(sim):
    return TRUTH_CATALOGUE.format(sim=sim) if TRUTH_CATALOGUE else f"{SIMS_DIR}/{sim}/catalogues/input/truth.fits"


def _stars_path(sim):
    if STARS_CATALOGUE:
        return STARS_CATALOGUE.format(sim=sim)
    if _HAS_GEN_STARS:
        return f"{SIMS_DIR}/{sim}/catalogues/input/stars.fits"
    return None


def _local_or_hats(path):
    return os.path.join(path, "hats.properties") if os.path.isdir(path) else path


_WT_INPUT = (
    _STAGE_INPUTS["weight_table"]
    if _STAGE_INPUTS["weight_table"]
    else ([] if WEIGHT_TABLE in ("self", "unit") else [_local_or_hats(WEIGHT_TABLE)])
)


wildcard_constraints:
    sim="|".join(SIMS),


# --- convenience targets --------------------------------------------------
if GENERATE is not None:

    rule im_generate_all:
        input:
            expand(f"{SIMS_DIR}/{{sim}}/basic_info.txt", sim=SIMS),


rule im_manifest_only:
    input:
        MANIFEST,


if CATALOGUES is None:

    rule im_shapepipe_all:
        input:
            expand(f"{OUTPUT_DIR}/{{sim}}/sp_products/final_cat_{{sim}}.hdf5", sim=SIMS),


rule im_calibrate_all:
    input:
        list(_SUMS_MAP.values()),


# --- login-node CADC staging rules (omitted on local shared roots) --------
for _vos_uri, (_vos_tag, _vos_sentinel) in _VOS_STAGE.items():

    rule:
        name: f"im_stage_vos_{_vos_tag}"
        localrule: True
        output:
            _vos_sentinel,
        params:
            uri=lambda wc, u=_vos_uri: shlex.quote(u),
        container:
            SIF
        shell:
            'python -c "import sys; from sp_validation.data_roots import local; local(sys.argv[1])" {params.uri}'


if _FIELD_STAGE is not None:

    rule im_stage_field:
        """Stage a real CFIS field (tiles + exposures -> READY.json) on the login node."""
        localrule: True
        output:
            ready=f"{_FIELD_STAGE[0]}/READY.json",
        params:
            field=lambda wc: shlex.quote(_FIELD_STAGE[0]),
            args=lambda wc: _FIELD_STAGE[1],
        container:
            SIF
        shell:
            "python -m sp_validation.image_sims.stage fetch {params.field} {params.args}"


# --- image generation (`narcissus`) ---------------------------------------
if GENERATE is not None:
    _twin_cfg = dict(
        _local_cfg["generate"],
        campaign_dir=_local_campaign,
        layout=LAYOUT,
        branches=SIM_BASES,
        output_root=SIMS_DIR,
        sim_num=NUM,
        psf_dict=PSF_DICT,
    )
    _twin_cfg.setdefault("psf_stamp", 51)
    if TILE_IDS is not None:
        _twin_cfg["tiles"] = TILE_IDS
    _TWIN_YAML = yaml.safe_dump(_twin_cfg, sort_keys=True)

    rule im_generate_config:
        """Materialise ``twin_config.yaml`` (tracked in ``params:`` so edits retrigger)."""
        localrule: True
        output:
            cfg=f"{OUTPUT_DIR}/twin_config.yaml",
        params:
            content=lambda wc: _TWIN_YAML,
        run:
            os.makedirs(os.path.dirname(output.cfg), exist_ok=True)
            with open(output.cfg, "w") as fh:
                fh.write(params.content)

    rule im_generate:
        """Generate simulated exposures, SWarp coadds, truth.fits, and psf_dict via narcissus.

        Skips existing FITS files for resume; bump ``num`` when changing
        ``generate:`` parameters.
        """
        input:
            cfg=f"{OUTPUT_DIR}/twin_config.yaml",
            staged=_GEN_STAGE_INPUTS,
        output:
            basic_info=expand(f"{SIMS_DIR}/{{sim}}/basic_info.txt", sim=SIMS),
            tiles=expand(f"{SIMS_DIR}/{{sim}}/tiles.txt", sim=SIMS),
            truth=expand(f"{SIMS_DIR}/{{sim}}/catalogues/input/truth.fits", sim=SIMS),
            stars=expand(f"{SIMS_DIR}/{{sim}}/catalogues/input/stars.fits", sim=SIMS) if _HAS_GEN_STARS else [],
            psf_dict=PSF_DICT,
        threads: GENERATE_THREADS
        container:
            SIF
        shell:
            "OMP_NUM_THREADS=1 python -m sp_validation.image_sims.generate {input.cfg} -j {threads}"


# --- manifest, ShapePipe, calibration, and m-bias -------------------------
rule im_manifest:
    """Build the campaign manifest from each branch's ``basic_info.txt``."""
    input:
        basic_info=expand(f"{SIMS_DIR}/{{sim}}/basic_info.txt", sim=SIMS),
    output:
        manifest=MANIFEST,
    params:
        branch_args=" ".join(f"--branch {b}" for b in SIM_BASES),
        layout=LAYOUT or "none",
    container:
        SIF
    shell:
        "python {BUILD_MANIFEST} --input-sims-base {SIMS_DIR} "
        "--layout {params.layout} --num {NUM} {params.branch_args} -o {output.manifest}"


if CATALOGUES is None:

    rule im_shapepipe_config:
        """Write ShapePipe's ``sp run`` configuration for one shear branch."""
        localrule: True
        input:
            basic_info=f"{SIMS_DIR}/{{sim}}/basic_info.txt",
            tiles=f"{SIMS_DIR}/{{sim}}/tiles.txt" if TILE_IDS is None else [],
            psf_dict=PSF_DICT if PSF_MODEL == "fake" else [],
        output:
            sp_config=f"{OUTPUT_DIR}/{{sim}}/sp_run.yaml",
        run:
            sim = wildcards.sim
            out_dir, sim_dir = f"{OUTPUT_DIR}/{sim}", f"{SIMS_DIR}/{sim}"
            os.makedirs(out_dir, exist_ok=True)
            tile_list = f"{out_dir}/tiles.txt" if TILE_IDS is not None else f"{sim_dir}/tiles.txt"
            if TILE_IDS is not None:
                with open(tile_list, "w") as fh:
                    fh.write("".join(f"{t}\n" for t in TILE_IDS))
            sp_cfg = {
                "run": sim,
                "input_type": "image_sims",
                "machine": SP_PROFILE,
                "psf_model": PSF_MODEL,
                "tile_list": tile_list,
                "retrieve": "symlink",
                "inputs": {"tiles": f"{sim_dir}/images/SP_tiles", "exposures": f"{sim_dir}/images/SP_exp"},
                "container": SIF,
                "outputs": {
                    "run_dir": f"{out_dir}/sp_run",
                    "products_dir": f"{out_dir}/sp_products",
                    "index_db": f"{out_dir}/sp_products/index/run_index.sqlite",
                },
            }
            if PSF_MODEL == "fake":
                sp_cfg["psf_dict"] = PSF_DICT
            with open(output.sp_config, "w") as fh:
                yaml.safe_dump(sp_cfg, fh, sort_keys=False)

    rule im_shapepipe:
        """Run ShapePipe's host-side ``sp run`` workflow for one branch."""
        localrule: True
        input:
            sp_config=f"{OUTPUT_DIR}/{{sim}}/sp_run.yaml",
        output:
            cat=f"{OUTPUT_DIR}/{{sim}}/sp_products/final_cat_{{sim}}.hdf5",
        params:
            sp_bin=f"{SHAPEPIPE_REPO}/workflow/bin/sp",
            sp_container_env="" if SIF.startswith("docker://") else f"SP_CONTAINER={SIF} ",
        threads: workflow.cores if "--in-allocation" in SP_ARGS else 1
        shell:
            "SP_PROFILE={SP_PROFILE} {params.sp_container_env}"
            "{params.sp_bin} run -c {input.sp_config} {SP_ARGS}"


def _calibrate_z_args(sim):
    parts = []
    stars = _stars_path(sim)
    if stars and STAR_MASK != "none":
        parts += ["--stars", shlex.quote(stars), "--star-mask", shlex.quote(STAR_MASK)]
    if Z_BIN_IDS:
        zbins = [f"{OUTPUT_DIR}/{sim}/response_sums_{SHAPE}_zbin{b}.npz" for b in Z_BIN_IDS]
        parts += [
            "--truth", shlex.quote(_truth_path(sim)),
            "--z-bin-edges", *(str(e) for e in Z_BIN_EDGES),
            "--z-match", shlex.quote(Z_MATCH),
            "--max-radius-arcsec", str(Z_MATCH_RADIUS),
            "--zbin-out", *(shlex.quote(p) for p in zbins),
            "--match-summary-out", shlex.quote(f"{OUTPUT_DIR}/{sim}/truth_match_{SHAPE}.yaml"),
        ]
        if SKILLS_CATALOGUE:
            parts += ["--skills-glob", shlex.quote(SKILLS_CATALOGUE)]
    return " ".join(parts)


def _mbias_cli_args():
    parts = [f"--sums {shlex.quote(f'{b}={p}')}" for b, p in _SUMS_MAP.items()]
    if _ZBIN_MAP:
        parts += [
            f"--zbin-sums {shlex.quote(f'{b}:{k}={p}')}"
            for b, bins in _ZBIN_MAP.items()
            for k, p in bins.items()
        ]
        parts += [
            f"--match-summary {shlex.quote(f'{b}={p}')}"
            for b, p in _MATCH_MAP.items()
        ]
    parts += [
        "--weight-table", shlex.quote(WEIGHT_TABLE),
        "--des-min-count", str(IMSIM["des_min_count"]),
        "--response-estimator", RESPONSE_ESTIMATOR,
        "--sif", shlex.quote(SIF),
        "--sp-validation-repo", shlex.quote(SPV_REPO),
    ]
    if SHAPEPIPE_REPO:
        parts += ["--shapepipe-repo", shlex.quote(SHAPEPIPE_REPO)]
    return " ".join(parts)


rule im_calibrate:
    """Accumulate global and optional per-true-z-bin metacalibration sums."""
    input:
        cat=lambda wc: _local_or_hats(_catalogue_path(wc.sim)),
        mask=os.path.join(SPV_REPO, MASK_CONFIG),
        mask_per_image=os.path.join(SPV_REPO, MASK_PER_IMAGE),
        truth=lambda wc: [_truth_path(wc.sim)] if Z_BIN_IDS else [],
        stars=lambda wc: [_stars_path(wc.sim)] if (_stars_path(wc.sim) and STAR_MASK != "none") else [],
        skills=_STAGE_INPUTS["skills"],
    output:
        sums=f"{OUTPUT_DIR}/{{sim}}/response_sums_{SHAPE}.npz",
        selection=f"{OUTPUT_DIR}/{{sim}}/selection_{SHAPE}.yaml",
        zbins=[f"{OUTPUT_DIR}/{{sim}}/response_sums_{SHAPE}_zbin{b}.npz" for b in Z_BIN_IDS],
        match_summary=f"{OUTPUT_DIR}/{{sim}}/truth_match_{SHAPE}.yaml" if Z_BIN_IDS else [],
    params:
        cat_path=lambda wc: shlex.quote(_catalogue_path(wc.sim)),
        z_args=lambda wc: _calibrate_z_args(wc.sim),
    container:
        SIF
    shell:
        "python {SPV_REPO}/workflow/scripts/im_calibrate.py "
        "--catalogue {params.cat_path} --mask {input.mask} "
        "--mask-per-image {input.mask_per_image} --selection-out {output.selection} "
        "--sums-out {output.sums} {params.z_args}"


rule im_mbias:
    """Global and optional per-true-z-bin multiplicative/additive shear bias."""
    input:
        manifest=MANIFEST,
        mask=f"{OUTPUT_DIR}/{SIMS[0]}/selection_{SHAPE}.yaml",
        sums=list(_SUMS_MAP.values()),
        zbins=[p for d in _ZBIN_MAP.values() for p in d.values()] if _ZBIN_MAP else [],
        match_summaries=list(_MATCH_MAP.values()) if _MATCH_MAP else [],
        table=_WT_INPUT,
    output:
        results=f"{OUTPUT_DIR}/results/m_bias_results.yaml",
    params:
        cli_args=lambda wc: _mbias_cli_args(),
    container:
        SIF
    shell:
        "python {SPV_REPO}/workflow/scripts/im_mbias.py "
        "--manifest {input.manifest} --mask {input.mask} "
        "{params.cli_args} -o {output.results}"
