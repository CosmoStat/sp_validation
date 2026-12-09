"""End-to-end image-simulation orchestration: twin generation -> ShapePipe -> m(z).

Supports three seamless entry points from one schema under ``config["image_sims"]``:

1. **End-to-end (``generate:`` set):** runs ``unions-twin`` (``MultiBand_ImSim``
   + ``swarp``, both baked into the ``sp_validation`` container) to generate
   isolated (``grid``) or blended (``skills``) simulated tiles and exposures,
   then drives ShapePipe via ``sp run``, calibrates, and measures ``m``/``c``.
2. **Pre-built images (``generate: null``, ``catalogues: null``):** starts from
   existing simulated tiles under ``input_sims_base`` and drives ShapePipe via
   ``sp run`` -> calibrate -> ``im_mbias``.
3. **Pre-merged catalogues (``catalogues:`` set):** skips ShapePipe and
   calibrates directly from ShapePipe HDF5 (``final_cat_{sim}.hdf5``) or HATS
   catalogue directories via :class:`sp_validation.io.Catalogue`.

When ``z_bin_edges`` is configured, ``im_calibrate`` matches detections to each
branch's input ``truth.fits`` within ``z_match_radius_arcsec`` and writes one
standard :class:`sp_validation.response.Sums` archive per true-redshift bin, and
``im_mbias`` writes per-bin ``m_i``, ``c_i``, and tile-jackknife covariances
alongside the global result in ``m_bias_results.yaml``.
"""

import os
import shlex
import shutil

import yaml

IMSIM = common._data_roots.expand(config["image_sims"])

# --- fail-fast schema check ----------------------------------------------
_REQUIRED_KEYS = {
    "output_dir",
    "sims_dir",
    "num",
}
_OPTIONAL_KEYS = {
    "sif",
    "layout",
    "branches",
    "tile_ids",
    "generate",
    "generate_threads",
    "catalogues",
    "shapepipe_repo",
    "sp_profile",
    "sp_args",
    "psf_model",
    "psf_dict",
    "shape",
    "mask_config",
    "weight_table",
    "des_min_count",
    "z_bin_edges",
    "z_match",
    "z_match_radius_arcsec",
    "truth_catalogue",
    "skills_catalogue",
}
_ALLOWED_KEYS = _REQUIRED_KEYS | _OPTIONAL_KEYS

_unknown = set(IMSIM) - _ALLOWED_KEYS
if _unknown:
    raise ValueError(
        "image_sims: unknown config key(s) "
        f"{sorted(_unknown)} -- check for a typo (allowed keys: "
        f"{sorted(_ALLOWED_KEYS)})"
    )
_missing = sorted(_REQUIRED_KEYS - set(IMSIM))
if _missing:
    raise ValueError(
        "image_sims: missing required key(s) "
        f"{_missing} -- set them in the run config "
        "(see workflow/image_sims/examples/)"
    )

# --- container & repositories ---------------------------------------------
SIF = common.resolve_container(IMSIM["sif"])
SPV_REPO = str(common.REPO_ROOT)


def _discover_shapepipe_repo(configured):
    if configured:
        return configured
    if env := os.environ.get("SHAPEPIPE_REPO"):
        return env
    if sp_bin := shutil.which("sp"):
        # Expected layout: <repo>/workflow/bin/sp
        candidate = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(sp_bin))))
        if os.path.isfile(os.path.join(candidate, "workflow", "bin", "sp")):
            return candidate
    return None


# --- directories, layout, and branches ------------------------------------
OUTPUT_DIR = IMSIM["output_dir"]
SIMS_DIR = IMSIM["sims_dir"]
NUM = str(IMSIM["num"])
LAYOUT = IMSIM["layout"]
_SUFFIX = f"_{LAYOUT}_{NUM}" if LAYOUT and LAYOUT != "none" else f"_{NUM}"
SIM_BASES = list(IMSIM["branches"])
SIMS = [f"{base}{_SUFFIX}" for base in SIM_BASES]
MANIFEST = f"{OUTPUT_DIR}/manifest.yaml"
BUILD_MANIFEST = f"{SPV_REPO}/workflow/scripts/im_build_manifest.py"

# --- mode switches --------------------------------------------------------
GENERATE = IMSIM["generate"]
GENERATE_THREADS = int(IMSIM["generate_threads"])
CATALOGUES = IMSIM["catalogues"]
SHAPEPIPE_REPO = _discover_shapepipe_repo(IMSIM["shapepipe_repo"])
SP_PROFILE = IMSIM["sp_profile"]
SP_ARGS = IMSIM["sp_args"]
PSF_MODEL = IMSIM["psf_model"]
TILE_IDS = list(IMSIM["tile_ids"]) if IMSIM["tile_ids"] is not None else None

_LAYOUT_TAG = LAYOUT if LAYOUT and LAYOUT != "none" else "sim"
PSF_DICT = IMSIM["psf_dict"]
if PSF_DICT is None and GENERATE is not None:
    PSF_DICT = f"{SIMS_DIR}/psf_dict_{_LAYOUT_TAG}_{NUM}.pickle"

if CATALOGUES is None:
    if not SHAPEPIPE_REPO:
        raise ValueError(
            "image_sims: set 'shapepipe_repo' (or export SHAPEPIPE_REPO / put "
            "'sp' on PATH) to run ShapePipe, or set 'catalogues' to start from "
            "pre-merged HDF5/HATS catalogues"
        )
    if PSF_MODEL == "fake" and not PSF_DICT:
        raise ValueError(
            "image_sims: 'psf_dict' is required when running ShapePipe with "
            "psf_model='fake' on pre-built images"
        )

if GENERATE is not None:
    _gen_required = {
        "campaign_dir",
        "skills",
        "mag_column",
        "mag_range",
        "shear",
        "seed",
        "psf",
    }
    _missing_gen = sorted(_gen_required - set(GENERATE))
    if _missing_gen:
        raise ValueError(
            f"image_sims.generate: missing required key(s) {_missing_gen}"
        )
    _psf_cfg = GENERATE["psf"]
    if not isinstance(_psf_cfg, dict) or _psf_cfg.get("model") not in ("psfex", "moffat"):
        raise ValueError(
            "image_sims.generate.psf: must be a mapping with model 'psfex' or 'moffat'"
        )
    if _psf_cfg["model"] == "psfex" and not _psf_cfg.get("psfex_models"):
        raise ValueError(
            "image_sims.generate.psf: 'psfex_models' is required when model='psfex'"
        )
    if _psf_cfg["model"] == "moffat" and not GENERATE.get("stars"):
        raise ValueError(
            "image_sims.generate: 'stars' is required when psf.model='moffat'"
        )

# --- self-staging from CADC VOSpace (login-node localrules) ---------------
# Shared cluster roots (Fir/Nibi) resolve to local directories, so _VOS_STAGE
# stays empty and zero staging rules enter the DAG. When a root falls back to
# `vos:` (Candide, fresh machine) or `generate.stage:` requests a new CFIS
# field, login-node `localrule`s fetch inputs into `~/.cache/sp_validation/vos`
# (or `campaign_dir`) so compute rules only ever receive local paths.
_VOS_STAGE = {}  # uri -> (tag, sentinel_path)


def _vos_cache_path(uri):
    return str(common._data_roots.CACHE / uri.removeprefix("vos:").strip("/"))


def _stage_vos(tag, value, *, is_dir=False, allow_glob=False):
    """Map a local path or ``vos:`` URI to ``(local_value, sentinel_list)``."""
    if not isinstance(value, str) or not value.startswith("vos:"):
        return value, []
    if allow_glob and any(ch in value for ch in "*?["):
        parent_uri, pattern = value.rsplit("/", 1)
        local_dir, sentinel = _stage_vos(tag, parent_uri, is_dir=True)
        return f"{local_dir}/{pattern}", sentinel
    target = _vos_cache_path(value)
    sentinel = f"{target}.complete" if is_dir else target
    _VOS_STAGE.setdefault(value, (tag, sentinel))
    return target, [_VOS_STAGE[value][1]]


# --- calibration & true-z binning ----------------------------------------
SHAPE = IMSIM["shape"]
MASK_CONFIG = IMSIM["mask_config"]
WEIGHT_TABLE = IMSIM["weight_table"]
if WEIGHT_TABLE not in ("self", "unit"):
    _wt_is_dir = not bool(os.path.splitext(WEIGHT_TABLE)[1])
    WEIGHT_TABLE, _WT_STAGE_INPUTS = _stage_vos(
        "weight_table", WEIGHT_TABLE, is_dir=_wt_is_dir
    )
else:
    _WT_STAGE_INPUTS = []

Z_BIN_EDGES = (
    [float(e) for e in IMSIM["z_bin_edges"]]
    if IMSIM["z_bin_edges"] is not None
    else None
)
Z_BIN_IDS = list(range(1, len(Z_BIN_EDGES))) if Z_BIN_EDGES is not None else []
Z_MATCH = IMSIM["z_match"]
Z_MATCH_RADIUS = float(IMSIM["z_match_radius_arcsec"])
TRUTH_CATALOGUE = IMSIM["truth_catalogue"]

_GENERATE_LOCAL = None
_GEN_STAGE_INPUTS = []
_FIELD_STAGE = None  # (local_dir, cli_args) when im_stage_field is needed
if GENERATE is not None:
    _GENERATE_LOCAL = dict(GENERATE)
    _stage_cfg = _GENERATE_LOCAL.pop("stage", None)
    _GENERATE_LOCAL["skills"], _s = _stage_vos(
        "skills", GENERATE["skills"], allow_glob=True
    )
    _GEN_STAGE_INPUTS.extend(_s)

    _psf_local = dict(GENERATE["psf"])
    if _psf_local["model"] == "psfex":
        _psf_local["psfex_models"], _s = _stage_vos(
            "psfex_models", _psf_local["psfex_models"], is_dir=True
        )
        _GEN_STAGE_INPUTS.extend(_s)
    elif _psf_local["model"] == "moffat":
        _GENERATE_LOCAL["stars"], _s = _stage_vos(
            "stars", GENERATE["stars"], is_dir=True
        )
        _GEN_STAGE_INPUTS.extend(_s)
    _GENERATE_LOCAL["psf"] = _psf_local

    if GENERATE.get("star_population"):
        _spop = dict(GENERATE["star_population"])
        _spop["catalogue"], _s = _stage_vos(
            "star_population", _spop["catalogue"], is_dir=False
        )
        _GEN_STAGE_INPUTS.extend(_s)
        _GENERATE_LOCAL["star_population"] = _spop

    _raw_campaign = GENERATE["campaign_dir"]
    if _raw_campaign.startswith("vos:"):
        _local_campaign = _vos_cache_path(_raw_campaign)
        _GENERATE_LOCAL["campaign_dir"] = _local_campaign
        _FIELD_STAGE = (
            _local_campaign,
            f"--tiles-uri {shlex.quote(_raw_campaign.rstrip('/') + '/tiles.txt')}",
        )
    elif _stage_cfg is not None:
        if not isinstance(_stage_cfg, dict):
            raise ValueError("image_sims.generate.stage: must be a mapping")
        if "tiles" in _stage_cfg:
            _tile_args = " ".join(shlex.quote(str(t)) for t in _stage_cfg["tiles"])
            _FIELD_STAGE = (_raw_campaign, f"--tiles {_tile_args}")
        elif "seed" in _stage_cfg:
            if "n" not in _stage_cfg or "manifest" not in _stage_cfg:
                raise ValueError(
                    "image_sims.generate.stage: 'seed' requires 'n' and 'manifest'"
                )
            _FIELD_STAGE = (
                _raw_campaign,
                f"--seed {shlex.quote(str(_stage_cfg['seed']))} "
                f"--n {int(_stage_cfg['n'])} "
                f"--manifest {shlex.quote(str(_stage_cfg['manifest']))}",
            )
        else:
            raise ValueError(
                "image_sims.generate.stage: set 'tiles' or 'seed' + 'n' + 'manifest'"
            )
    if _FIELD_STAGE is not None:
        _GEN_STAGE_INPUTS.append(f"{_FIELD_STAGE[0]}/READY.json")

_SKILLS_STAGE_INPUTS = []
SKILLS_CATALOGUE = IMSIM["skills_catalogue"] or (
    _GENERATE_LOCAL["skills"] if _GENERATE_LOCAL is not None else None
)
if Z_BIN_EDGES is not None and SKILLS_CATALOGUE:
    SKILLS_CATALOGUE, _SKILLS_STAGE_INPUTS = _stage_vos(
        "skills", SKILLS_CATALOGUE, allow_glob=True
    )


def _weight_table_input():
    if _WT_STAGE_INPUTS:
        return _WT_STAGE_INPUTS
    if WEIGHT_TABLE in ("self", "unit"):
        return []
    if os.path.isdir(WEIGHT_TABLE):
        return [os.path.join(WEIGHT_TABLE, "hats.properties")]
    return [WEIGHT_TABLE]


def _catalogue_path(sim):
    if CATALOGUES:
        return CATALOGUES.format(sim=sim)
    return f"{OUTPUT_DIR}/{sim}/sp_products/final_cat_{sim}.hdf5"


def _catalogue_input(wildcards):
    path = _catalogue_path(wildcards.sim)
    if os.path.isdir(path):
        return os.path.join(path, "hats.properties")
    return path


def _truth_path(sim):
    if TRUTH_CATALOGUE:
        return TRUTH_CATALOGUE.format(sim=sim)
    return f"{SIMS_DIR}/{sim}/catalogues/input/truth.fits"


def _truth_input(wildcards):
    if Z_BIN_EDGES is None:
        return []
    return [_truth_path(wildcards.sim)]


def _zbin_sums_path(sim, bin_id):
    return f"{OUTPUT_DIR}/{sim}/response_sums_{SHAPE}_zbin{bin_id}.npz"


def _match_summary_path(sim):
    return f"{OUTPUT_DIR}/{sim}/truth_match_{SHAPE}.yaml"


def _twin_config_dict():
    twin_cfg = dict(_GENERATE_LOCAL)
    twin_cfg["layout"] = LAYOUT
    twin_cfg["branches"] = SIM_BASES
    twin_cfg["output_root"] = SIMS_DIR
    twin_cfg["sim_num"] = NUM
    twin_cfg["psf_dict"] = PSF_DICT
    twin_cfg.setdefault("psf_stamp", 51)
    if TILE_IDS is not None:
        twin_cfg["tiles"] = TILE_IDS
    return twin_cfg


def _twin_config_yaml():
    return yaml.safe_dump(_twin_config_dict(), sort_keys=True)


def _sp_container_env():
    """Export SP_CONTAINER only for a local SIF/sandbox path.

    ShapePipe's container.py requires SP_CONTAINER to exist on disk; registry
    URIs (``docker://...``) are handled via sp_run.yaml's ``container:`` key.
    """
    if SIF.startswith("docker://"):
        return ""
    return f"SP_CONTAINER={SIF} "


wildcard_constraints:
    sim="|".join(SIMS),


# ==========================================================================
# Convenience targets
# ==========================================================================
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
            expand(
                f"{OUTPUT_DIR}/{{sim}}/sp_products/final_cat_{{sim}}.hdf5",
                sim=SIMS,
            ),


rule im_calibrate_all:
    input:
        expand(f"{OUTPUT_DIR}/{{sim}}/response_sums_{SHAPE}.npz", sim=SIMS),


# ==========================================================================
# Rules
# ==========================================================================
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
            'python -c "import sys; from sp_validation.data_roots import local; '
            'local(sys.argv[1])" {params.uri}'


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


if GENERATE is not None:
    _TWIN_YAML = _twin_config_yaml()

    localrules:
        im_generate_config,

    rule im_generate_config:
        """Materialise the ``unions-twin`` YAML configuration for this run.

        Carrying the serialized config in ``params:`` ensures Snakemake
        retriggers generation whenever any ``generate:`` knob changes.
        """
        output:
            cfg=f"{OUTPUT_DIR}/twin_config.yaml",
        params:
            content=lambda wc: _TWIN_YAML,
        run:
            os.makedirs(os.path.dirname(output.cfg), exist_ok=True)
            with open(output.cfg, "w") as fh:
                fh.write(params.content)

    rule im_generate:
        """Generate simulated exposures, SWarp coadd tiles, truth.fits and psf_dict.

        ``unions-twin`` resumes by skipping existing exposure/tile FITS files,
        so bump ``image_sims.num`` (or remove the old ``sims_dir`` outputs) when
        changing ``generate:`` parameters.
        """
        input:
            cfg=f"{OUTPUT_DIR}/twin_config.yaml",
            staged=_GEN_STAGE_INPUTS,
        output:
            basic_info=expand(
                f"{SIMS_DIR}/{{sim}}/basic_info.txt", sim=SIMS
            ),
            tiles=expand(f"{SIMS_DIR}/{{sim}}/tiles.txt", sim=SIMS),
            truth=expand(
                f"{SIMS_DIR}/{{sim}}/catalogues/input/truth.fits",
                sim=SIMS,
            ),
            psf_dict=PSF_DICT,
        threads: GENERATE_THREADS
        container:
            SIF
        shell:
            "OMP_NUM_THREADS=1 unions-twin {input.cfg} -j {threads}"


rule im_manifest:
    """Build the campaign manifest from each branch's ``basic_info.txt``."""
    input:
        basic_info=expand(
            f"{SIMS_DIR}/{{sim}}/basic_info.txt", sim=SIMS
        ),
    output:
        manifest=MANIFEST,
    params:
        branch_args=lambda wc: " ".join(f"--branch {b}" for b in SIM_BASES),
        sims_dir=SIMS_DIR,
        layout=LAYOUT or "none",
        num=NUM,
    container:
        SIF
    shell:
        "python {BUILD_MANIFEST} "
        "--input-sims-base {params.sims_dir} "
        "--layout {params.layout} --num {params.num} "
        "{params.branch_args} -o {output.manifest}"


if CATALOGUES is None:

    localrules:
        im_shapepipe_config,
        im_shapepipe,

    rule im_shapepipe_config:
        """Write ShapePipe's ``sp run`` configuration for one shear branch."""
        input:
            basic_info=f"{SIMS_DIR}/{{sim}}/basic_info.txt",
            tiles=(
                f"{SIMS_DIR}/{{sim}}/tiles.txt"
                if TILE_IDS is None
                else []
            ),
            psf_dict=PSF_DICT if PSF_MODEL == "fake" else [],
        output:
            sp_config=f"{OUTPUT_DIR}/{{sim}}/sp_run.yaml",
        params:
            run_dir=lambda wc: f"{OUTPUT_DIR}/{wc.sim}/sp_run",
            products_dir=lambda wc: f"{OUTPUT_DIR}/{wc.sim}/sp_products",
            sim_dir=lambda wc: f"{SIMS_DIR}/{wc.sim}",
            tile_list=lambda wc: (
                f"{OUTPUT_DIR}/{wc.sim}/tiles.txt"
                if TILE_IDS is not None
                else f"{SIMS_DIR}/{wc.sim}/tiles.txt"
            ),
            psf_model=PSF_MODEL,
            sp_profile=SP_PROFILE,
            sif=SIF,
        run:
            os.makedirs(os.path.dirname(output.sp_config), exist_ok=True)
            if TILE_IDS is not None:
                with open(params.tile_list, "w") as fh:
                    fh.write("".join(f"{t}\n" for t in TILE_IDS))
            sp_cfg = {
                "run": wildcards.sim,
                "input_type": "image_sims",
                "machine": params.sp_profile,
                "psf_model": params.psf_model,
                "tile_list": params.tile_list,
                "retrieve": "symlink",
                "inputs": {
                    "tiles": f"{params.sim_dir}/images/SP_tiles",
                    "exposures": f"{params.sim_dir}/images/SP_exp",
                },
                "container": params.sif,
                "outputs": {
                    "run_dir": params.run_dir,
                    "products_dir": params.products_dir,
                    "index_db": f"{params.products_dir}/index/run_index.sqlite",
                },
            }
            if params.psf_model == "fake":
                sp_cfg["psf_dict"] = PSF_DICT
            with open(output.sp_config, "w") as fh:
                yaml.safe_dump(sp_cfg, fh, sort_keys=False)

    rule im_shapepipe:
        """Process one simulated branch through ShapePipe's ``sp run`` workflow.

        Runs host-side (no ``container:`` wrapper) because ``sp run`` launches
        its own Apptainer-wrapped Snakemake DAG under ``SP_PROFILE``. Uses
        ``threads: workflow.cores`` so branches run one at a time inside a
        shared allocation rather than oversubscribing cores and memory.
        """
        input:
            sp_config=f"{OUTPUT_DIR}/{{sim}}/sp_run.yaml",
        output:
            cat=f"{OUTPUT_DIR}/{{sim}}/sp_products/final_cat_{{sim}}.hdf5",
        params:
            sp_bin=f"{SHAPEPIPE_REPO}/workflow/bin/sp",
            sp_profile=SP_PROFILE,
            sp_args=SP_ARGS,
            sp_container_env=_sp_container_env(),
        threads: workflow.cores
        shell:
            "SP_PROFILE={params.sp_profile} {params.sp_container_env}"
            "{params.sp_bin} run -c {input.sp_config} {params.sp_args}"


rule im_calibrate:
    """Accumulate global and optional per-true-z-bin metacalibration sums.

    Reads either ShapePipe's ``final_cat_{sim}.hdf5`` or a HATS catalogue
    directory through :class:`sp_validation.io.Catalogue`.
    """
    input:
        cat=_catalogue_input,
        mask=os.path.join(SPV_REPO, MASK_CONFIG),
        truth=_truth_input,
        skills=_SKILLS_STAGE_INPUTS,
    output:
        sums=f"{OUTPUT_DIR}/{{sim}}/response_sums_{SHAPE}.npz",
        zbins=(
            [
                f"{OUTPUT_DIR}/{{sim}}/response_sums_{SHAPE}_zbin{b}.npz"
                for b in Z_BIN_IDS
            ]
            if Z_BIN_IDS
            else []
        ),
        match_summary=(
            f"{OUTPUT_DIR}/{{sim}}/truth_match_{SHAPE}.yaml"
            if Z_BIN_IDS
            else []
        ),
    params:
        cat_path=lambda wc: _catalogue_path(wc.sim),
        truth_path=lambda wc: (
            _truth_path(wc.sim) if Z_BIN_EDGES is not None else None
        ),
        z_bin_edges=Z_BIN_EDGES,
        z_match=Z_MATCH,
        max_radius_arcsec=Z_MATCH_RADIUS,
        skills_glob=lambda wc: SKILLS_CATALOGUE,
    container:
        SIF
    script:
        "../scripts/im_calibrate.py"


rule im_mbias:
    """Global and optional per-true-z-bin multiplicative/additive shear bias."""
    input:
        manifest=MANIFEST,
        sums=expand(
            f"{OUTPUT_DIR}/{{sim}}/response_sums_{SHAPE}.npz", sim=SIMS
        ),
        zbins=(
            [
                _zbin_sums_path(sim, b)
                for sim in SIMS
                for b in Z_BIN_IDS
            ]
            if Z_BIN_IDS
            else []
        ),
        match_summaries=(
            [_match_summary_path(sim) for sim in SIMS] if Z_BIN_IDS else []
        ),
        table=_weight_table_input(),
    output:
        results=f"{OUTPUT_DIR}/results/m_bias_results.yaml",
    params:
        sums={
            base: f"{OUTPUT_DIR}/{sim}/response_sums_{SHAPE}.npz"
            for base, sim in zip(SIM_BASES, SIMS)
        },
        zbin_sums=(
            {
                base: {b: _zbin_sums_path(sim, b) for b in Z_BIN_IDS}
                for base, sim in zip(SIM_BASES, SIMS)
            }
            if Z_BIN_IDS
            else None
        ),
        match_summaries=(
            {
                base: _match_summary_path(sim)
                for base, sim in zip(SIM_BASES, SIMS)
            }
            if Z_BIN_IDS
            else None
        ),
        weight_table=lambda wc: WEIGHT_TABLE,
        des_min_count=IMSIM["des_min_count"],
        sif=SIF,
        shapepipe_repo=SHAPEPIPE_REPO,
        sp_validation_repo=SPV_REPO,
    container:
        SIF
    script:
        "../scripts/im_mbias.py"
