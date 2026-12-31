"""Unified five-band image-simulation orchestration: Narcissus -> ShapePipe edge -> m.

One route under ``config["image_sims"]``:
1. Optional five-band drawing (``generate:`` set): calls ``sp_validation.image_sims.generate``
   (thin bridge to ``narcissus.images.five_band``) per pair into ``set_dir``.
2. Optional ShapePipe ``edge`` measurement (``measure: true``): writes current
   ShapePipe ``edge`` configs (``photometry:``, ``psf_model: fitted``, ``hsc_z_dir``,
   optional ``hsc_g_dir``) and runs ``sp run`` per 2-tile chunk and shear, plus
   ``run.json`` / ``config.yaml`` provenance.
3. Scoring (``im_mbias``): calls ``workflow/scripts/im_mbias.py`` ->
   ``sp_validation.image_sims.score`` with 0.5° x 0.5° tile clipping,
   ``R_across / (1 + g^2)``, star-body cut ``MASK_NATIVE & 2 == 0``,
   ``NGMIX_SNR_R`` where z is fitted, pair and 5'-cell jackknife errors, splits,
   and optional ``--against`` paired differences.
"""

import json
import os
import re
import shlex
import shutil
import subprocess

import yaml

SPV_REPO = str(common.REPO_ROOT)
_RAW_IMSIM = dict(config["image_sims"])
for _cli_key in (
    "set_dir",
    "output_dir",
    "run_dir",
    "against_run_dir",
    "pairs",
    "bg",
    "stage",
    "generate",
    "measure",
    "score_by",
    "fit_z",
    "fit_g",
    "shapepipe_repo",
):
    if _cli_key in config:
        _RAW_IMSIM[_cli_key] = config[_cli_key]
if isinstance(_RAW_IMSIM.get("pairs"), str):
    _RAW_IMSIM["pairs"] = [p.strip() for p in _RAW_IMSIM["pairs"].split(",") if p.strip()]
if _RAW_IMSIM.get("stage") in (True, "true", "True"):
    _RAW_IMSIM["stage"] = {}
elif _RAW_IMSIM.get("stage") in (False, "false", "False"):
    _RAW_IMSIM["stage"] = None
if _RAW_IMSIM.get("generate") in (True, "true", "True"):
    _RAW_IMSIM["generate"] = {}
elif _RAW_IMSIM.get("generate") in (False, "false", "False"):
    _RAW_IMSIM["generate"] = None
if isinstance(_RAW_IMSIM.get("measure"), str):
    _RAW_IMSIM["measure"] = _RAW_IMSIM["measure"].lower() not in ("false", "0", "no")
if isinstance(_RAW_IMSIM.get("fit_z"), str):
    _RAW_IMSIM["fit_z"] = _RAW_IMSIM["fit_z"].lower() not in ("false", "0", "no")
if isinstance(_RAW_IMSIM.get("fit_g"), str):
    _RAW_IMSIM["fit_g"] = _RAW_IMSIM["fit_g"].lower() not in ("false", "0", "no")
IMSIM = common._data_roots.expand(_RAW_IMSIM)

with open(os.path.join(SPV_REPO, "workflow", "image_sims", "config.yaml")) as _fh:
    _ALLOWED_KEYS = set(yaml.safe_load(_fh)["image_sims"]) | {"set_dir", "output_dir"}
if _unknown := sorted(set(IMSIM) - _ALLOWED_KEYS):
    raise ValueError(
        f"image_sims: unknown config key(s) {_unknown} (allowed: {sorted(_ALLOWED_KEYS)})"
    )
if _missing := sorted({"set_dir", "output_dir"} - set(IMSIM)):
    raise ValueError(
        f"image_sims: missing required key(s) {_missing} (see workflow/image_sims/examples/)"
    )

# Refuse dropped pre-edge ShapePipe keys and psfex up front (including via sp_extra).
_DROPPED_SP_KEYS = {"tractor", "frostz", "aperture_photometry", "hsc_z_fit"}
_SP_EXTRA = dict(IMSIM["sp_extra"] or {})


def _validate_shapepipe_keys(cfg_dict, source="image_sims"):
    if bad := sorted(_DROPPED_SP_KEYS & set(cfg_dict)):
        raise ValueError(
            f"{source}: dropped pre-edge ShapePipe key(s) {bad}; "
            "use photometry:, fit_z:, and psf_model: fitted"
        )
    if cfg_dict.get("psf_model") == "psfex":
        raise ValueError(
            f"{source}.psf_model: 'psfex' was dropped on ShapePipe edge; use 'fitted' (or 'fake')"
        )


_validate_shapepipe_keys(_SP_EXTRA, source="image_sims.sp_extra")
_validate_shapepipe_keys({"psf_model": IMSIM["psf_model"]}, source="image_sims")

SIF = common.resolve_container(IMSIM["sif"])
GENERATE_SIF = common.resolve_container(IMSIM["generate_sif"]) if IMSIM["generate_sif"] else SIF
SET_DIR = str(IMSIM["set_dir"]).rstrip("/")
OUTPUT_DIR = str(IMSIM["output_dir"]).rstrip("/")
MEASURE = bool(IMSIM["measure"])
RUN_DIR = str(IMSIM["run_dir"]).rstrip("/") if IMSIM["run_dir"] else OUTPUT_DIR
AGAINST_RUN_DIR = (
    str(IMSIM["against_run_dir"]).rstrip("/") if IMSIM["against_run_dir"] else None
)
BG = str(IMSIM["bg"])
if BG not in ("synthetic", "real", "twin"):
    raise ValueError(f"image_sims.bg must be 'synthetic', 'real', or 'twin', got {BG!r}")
STAGE = IMSIM["stage"]
GENERATE = IMSIM["generate"]
GENERATE_THREADS = int(IMSIM["generate_threads"])
SHEARS = list(IMSIM["shears"])
# A twin is also measured without its injected galaxies, as the real tile is.
ARMS = SHEARS + (["uninjected"] if BG == "twin" else [])
SHEAR_AMPLITUDE = float(IMSIM["shear_amplitude"])
SP_PROFILE = IMSIM["sp_profile"]
SP_ARGS = IMSIM["sp_args"] or ""
SP_THREADS = int(IMSIM["sp_threads"])
SP_CONTAINER = IMSIM["sp_container"]
PSF_MODEL = IMSIM["psf_model"]
EXPOSURE_MASKING = IMSIM["exposure_masking"]
BANDS = IMSIM["bands"]
PHOTOZ_WEIGHTS = IMSIM["photoz_weights"]
if PHOTOZ_WEIGHTS is None:
    if STAGE is not None and STAGE.get("fetch_photoz", True):
        PHOTOZ_WEIGHTS = f"{SET_DIR}/aux/frostz_bundle-v4-own.npz"
    elif BG == "real" and REAL_AUX:
        PHOTOZ_WEIGHTS = f"{REAL_AUX}/frostz_bundle-v4-own.npz"
FIT_Z = bool(IMSIM["fit_z"])
FIT_G = bool(IMSIM["fit_g"])
HSC_G_COLOUR = bool(IMSIM["hsc_g_colour"])
REAL_FLATS = IMSIM.get("real_flats")
REAL_MASKS = IMSIM.get("real_masks")
REAL_AUX = IMSIM.get("real_aux")
REAL_DIR = str((GENERATE or {}).get("real_dir", f"{SET_DIR}/real"))
MASK_CONFIG = (
    "config/calibration/mask_per_image_detection.yaml"
    if BG == "real" and IMSIM["mask_config"] == "config/calibration/mask_per_image_detection_im_sim.yaml"
    else IMSIM["mask_config"]
)
SCORE_BY = IMSIM["score_by"]
SCORE_THREADS = int(IMSIM["score_threads"])
R_LIMIT = IMSIM["r_limit"]
STAR_LIGHT = bool(IMSIM["star_light"])
RESPONSE_CELLS = bool(IMSIM["response_cells"])
if IMSIM["tiles"] is not None:
    TILES_FILTER = list(IMSIM["tiles"])
    _bad_tiles = [t for t in TILES_FILTER if not isinstance(t, str)]
    if _bad_tiles:
        raise ValueError(
            f"image_sims.tiles: tile IDs must be quoted strings (e.g. '182.277'), got {_bad_tiles!r}"
        )
else:
    TILES_FILTER = None
Z_BIN_EDGES = (
    [float(e) for e in IMSIM["z_bin_edges"]]
    if IMSIM["z_bin_edges"] is not None
    else None
)
Z_MATCH = IMSIM["z_match"]
STAR_MASK = IMSIM["star_mask"] or "none"


def _discover_shapepipe_repo(configured):
    if configured or (configured := os.environ.get("SHAPEPIPE_REPO")):
        return configured
    if sp_bin := shutil.which("sp"):
        repo = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.realpath(sp_bin)))
        )
        if os.path.isfile(os.path.join(repo, "workflow", "bin", "sp")):
            return repo
    return None


def _git_head(repo):
    if not repo:
        return "unknown"
    try:
        return subprocess.check_output(
            ["git", "-C", repo, "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


SHAPEPIPE_REPO = _discover_shapepipe_repo(IMSIM["shapepipe_repo"])
if MEASURE and not SHAPEPIPE_REPO:
    raise ValueError(
        "image_sims: set 'shapepipe_repo' (or export SHAPEPIPE_REPO / put 'sp' on PATH) "
        "when measure=true, or set measure=false to score an existing run_dir"
    )
if MEASURE and BANDS and BANDS.strip() != "r" and PHOTOZ_WEIGHTS is None:
    raise ValueError(
        "image_sims.photoz_weights must be set when measuring multi-band simulations "
        "(leaving it null silently downgrades ShapePipe's chromatic PSF and Subaru g color law); "
        "set photoz_weights: '' explicitly to opt out"
    )
if MEASURE and FIT_G and HSC_G_COLOUR and not PHOTOZ_WEIGHTS:
    raise ValueError(
        "image_sims.hsc_g_colour is true with fit_g=true, which requires photoz_weights; "
        "set hsc_g_colour: false explicitly to opt out"
    )


def _stage_pairs_map():
    if STAGE is None:
        return None
    if pairs := STAGE.get("pairs"):
        return {str(k): [str(t) for t in v] for k, v in pairs.items()}
    tiles = [str(t) for t in (STAGE.get("tiles") or ())]
    if not tiles:
        raise ValueError("image_sims.stage must specify 'tiles' or 'pairs'")
    return {f"{i // 2:02d}": tiles[i : i + 2] for i in range(0, len(tiles), 2)}


_STAGED_PAIRS = _stage_pairs_map()


def _discover_pairs(set_dir, configured):
    if configured is not None:
        return [str(p) for p in configured]
    if _STAGED_PAIRS is not None:
        return sorted(_STAGED_PAIRS)
    blocks_dir = os.path.join(set_dir, "blocks")
    if os.path.isdir(blocks_dir):
        found = sorted(
            os.path.splitext(f)[0]
            for f in os.listdir(blocks_dir)
            if f.endswith(".json")
        )
        if found:
            return found
    raise ValueError(
        f"image_sims: set 'pairs' explicitly, configure 'stage:', or place block JSONs under {blocks_dir}"
    )


PAIRS = _discover_pairs(SET_DIR, IMSIM["pairs"])


def _pair_tile_chunks(pair):
    """Split a block's tiles into 2-tile chunks, matching ``sp_validation.image_sims.score``."""
    block_path = os.path.join(SET_DIR, "blocks", f"{pair}.json")
    if os.path.isfile(block_path):
        with open(block_path) as fh:
            tiles = list(json.load(fh)["tiles"])
    elif _STAGED_PAIRS is not None and pair in _STAGED_PAIRS:
        tiles = list(_STAGED_PAIRS[pair])
    else:
        raise FileNotFoundError(f"Block {block_path} not found and not listed in image_sims.stage")
    if not tiles:
        raise ValueError(f"Block {block_path} lists no tiles")
    return [tiles[i : i + 2] for i in range(0, len(tiles), 2)]


TASK_TILES = {}
for _pair in PAIRS:
    for _chunk in _pair_tile_chunks(_pair):
        TASK_TILES[(_pair, _chunk[0])] = _chunk

SP_COMPLETES = [
    f"{RUN_DIR}/out/{pair}_{first_tile}_{shear}/COMPLETE.json"
    for pair, first_tile in TASK_TILES
    for shear in ARMS
]


def _default_gaia(kind, pair):
    # Prefer unified HEALPix Gaia DR4 HDF5 when generated or present (matches real survey gaia_dr4_unions.h5).
    per_pair_h5 = f"{SET_DIR}/gaia/{pair}/gaia_dr4.h5"
    set_level_h5 = f"{SET_DIR}/gaia_dr4.h5"
    if GENERATE is not None or os.path.isfile(per_pair_h5):
        return per_pair_h5
    if os.path.isfile(set_level_h5):
        return set_level_h5
    per_pair = f"{SET_DIR}/gaia/{pair}/{kind}.npz"
    set_level = f"{SET_DIR}/{kind}.npz"
    if os.path.isfile(per_pair) or not os.path.isfile(set_level):
        return per_pair
    return set_level


def _resolve_pair_path(template, default_path, pair, shear=""):
    if not template:
        return default_path
    return str(template).replace("{pair}", pair).replace("{shear}", shear)


def _real_images_config(run, out_dir, images):
    """ShapePipe's survey configuration (``input_type: data``) for the real images
    under ``images`` (``tiles/`` and ``exposures/``), with galaxies in them or not."""
    inputs = {"tiles": f"{images}/tiles", "exposures": f"{images}/exposures"}
    for name, path in (("flats", REAL_FLATS), ("masks", REAL_MASKS), ("aux", REAL_AUX)):
        if path:
            inputs[name] = path
    sp_cfg = {
        "run": run,
        "input_type": "data",
        "machine": SP_PROFILE,
        "tile_list": f"{out_dir}/tiles.txt",
        "inputs": inputs,
        "outputs": {"products_dir": out_dir},
        "photometry": {"bands": BANDS},
        **_SP_EXTRA,
    }
    if SP_CONTAINER:
        sp_cfg["container"] = SP_CONTAINER
    _validate_shapepipe_keys(sp_cfg, source="image_sims (merged ShapePipe config)")
    return sp_cfg


def _build_shapepipe_config(pair, shear, first_tile):
    out_dir = f"{RUN_DIR}/out/{pair}_{first_tile}_{shear}"
    if BG == "real":
        return _real_images_config(
            f"{pair}_{first_tile}_{shear}", out_dir, f"{SET_DIR}/images/{pair}/{shear}"
        )

    rays = "-rays" if EXPOSURE_MASKING == "weightmask" else ""
    img_root = f"{SET_DIR}/images/{pair}/{shear}{rays}/images"
    bands_dir = f"{SET_DIR}/images/{pair}/{shear}/bands"

    gaia_star = _resolve_pair_path(
        IMSIM["gaia_star_cat"], _default_gaia("gaia_stars", pair), pair, shear
    )
    gaia_colour = _resolve_pair_path(
        IMSIM["gaia_colour_cat"], gaia_star, pair, shear
    )
    gaia_binary = _resolve_pair_path(
        IMSIM["gaia_binary_cat"], _default_gaia("gaia_binaries", pair), pair, shear
    )
    dust_map = _resolve_pair_path(
        IMSIM["dust_map"], f"{SET_DIR}/dust/{pair}.fits", pair, shear
    )

    sp_cfg = {
        "run": f"{pair}_{first_tile}_{shear}",
        "input_type": "image_sims",
        "machine": SP_PROFILE,
        "psf_model": PSF_MODEL,
        "exposure_masking": EXPOSURE_MASKING,
        "tile_list": f"{out_dir}/tiles.txt",
        "inputs": {
            "tiles": f"{img_root}/SP_tiles",
            "exposures": f"{img_root}/SP_exp",
            **({"flats": REAL_FLATS} if REAL_FLATS else {}),
        },
        "outputs": {
            "products_dir": out_dir,
        },
        "gaia_star_cat": gaia_star,
        "gaia_colour_cat": gaia_colour,
        "gaia_binary_cat": gaia_binary,
    }
    if SP_CONTAINER:
        sp_cfg["container"] = SP_CONTAINER
    if BANDS and BANDS.strip() != "r":
        photometry = {
            "bands": BANDS,
            "band_dirs": [bands_dir],
            "dust_map": dust_map,
        }
        if PHOTOZ_WEIGHTS is not None:
            photometry["photoz_weights"] = PHOTOZ_WEIGHTS
        sp_cfg["photometry"] = photometry
    else:
        sp_cfg["photometry"] = {
            "bands": "",
            "band_dirs": [],
            "dust_map": dust_map,
            "photoz_weights": "",
        }
    sp_cfg["hsc_z_dir"] = bands_dir if FIT_Z else ""
    if FIT_G:
        sp_cfg["hsc_g_dir"] = bands_dir
        sp_cfg["hsc_g_colour"] = HSC_G_COLOUR
    for k, v in _SP_EXTRA.items():
        if isinstance(v, str):
            sp_cfg[k] = v.replace("{pair}", pair).replace("{shear}", shear)
        else:
            sp_cfg[k] = v
    _validate_shapepipe_keys(sp_cfg, source="image_sims (merged ShapePipe config)")
    return sp_cfg


def _tile_list(block, tiles, wanted):
    """ShapePipe's tile list: each tile and the bands it was drawn in (those of the
    pair's donor; a real image has its own), of those in ``wanted``."""
    lines = []
    for tile in tiles:
        has = (block.get("tile_bands") or {}).get(tile) if BG == "real" else block.get("bands")
        bands = [b for b in ("u", "g", "r", "i", "z", "z2") if b in wanted and b in ("r", *(has or ()))]
        lines.append(f"{tile} {','.join(bands)}\n" if has is not None else f"{tile}\n")
    return "".join(lines)


def _run_metadata_payloads():
    """Provenance payloads written to ``{RUN_DIR}/run.json`` and ``config.yaml``."""
    meta = {
        "shapepipe": _git_head(SHAPEPIPE_REPO),
        "sp_validation": _git_head(SPV_REPO),
        "pairs": list(PAIRS),
        "shears": list(SHEARS),
    }
    cfg_summary = {
        "psf_model": PSF_MODEL,
        "exposure_masking": EXPOSURE_MASKING,
        "bands": BANDS,
        "hsc_z_dir": "bands" if FIT_Z else "",
        "hsc_g_dir": "bands" if FIT_G else "",
        "hsc_g_colour": HSC_G_COLOUR if FIT_G else False,
    }
    if PHOTOZ_WEIGHTS is not None:
        cfg_summary["photoz_weights"] = PHOTOZ_WEIGHTS
    if _SP_EXTRA:
        cfg_summary["sp_extra"] = _SP_EXTRA
    return (
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        yaml.safe_dump(cfg_summary, sort_keys=False),
    )


wildcard_constraints:
    pair="|".join(PAIRS),
    first_tile="|".join(sorted({ft for _, ft in TASK_TILES})),
    shear="|".join(ARMS),


# --- convenience targets --------------------------------------------------
if GENERATE is not None:

    rule im_generate_all:
        input:
            expand(f"{SET_DIR}/images/{{pair}}/arms.txt", pair=PAIRS),


if MEASURE:

    rule im_shapepipe_all:
        input:
            SP_COMPLETES,
            f"{RUN_DIR}/run.json",
            f"{RUN_DIR}/config.yaml",


# --- self-staging from public & CADC archive sources ----------------------
_SP_HEAD = _git_head(SHAPEPIPE_REPO)
_STAGE_CFG = dict(STAGE or {}, set_dir=SET_DIR)
_EXTRA_STAGE_BANDS = [b.strip() for b in re.split("[,/]", str(BANDS or "")) if b.strip() and b.strip() != "r"]
_STAGE_CFG.setdefault("keep_real_exposures", BG == "real")
_STAGE_CFG.setdefault("keep_real_coadds", BG == "twin" or bool(_EXTRA_STAGE_BANDS))
_STAGE_CFG.setdefault("bright_stars", True)
_HOST_CERT = os.path.expanduser("~/.ssl/cadcproxy.pem")
if os.path.isfile(_HOST_CERT):
    _STAGE_CFG.setdefault("cert", _HOST_CERT)
if _SP_HEAD != "unknown":
    _STAGE_CFG.setdefault("shapepipe", _SP_HEAD)
if _EXTRA_STAGE_BANDS:
    _STAGE_CFG.setdefault("bands", _EXTRA_STAGE_BANDS)
if BG in ("synthetic", "twin"):
    _STAGE_CFG.setdefault("fetch_stars", True)
_STAGE_YAML = yaml.safe_dump(_STAGE_CFG, sort_keys=True)


rule im_stage_config:
    """Materialise ``stage_config.yaml`` (tracked in ``params:`` so edits retrigger)."""
    localrule: True
    output:
        cfg=f"{OUTPUT_DIR}/stage_config.yaml",
    params:
        content=lambda wc: _STAGE_YAML,
    run:
        os.makedirs(os.path.dirname(output.cfg), exist_ok=True)
        with open(output.cfg, "w") as fh:
            fh.write(params.content)


rule im_stage:
    """Fetch and build all image-simulation inputs from public and CADC archive sources."""
    localrule: True
    input:
        cfg=f"{OUTPUT_DIR}/stage_config.yaml",
    output:
        manifest=f"{SET_DIR}/staged.json",
        blocks=expand(f"{SET_DIR}/blocks/{{pair}}.json", pair=PAIRS),
    container:
        SIF
    shell:
        "python -m sp_validation.image_sims.stage {input.cfg}"


# --- five-band forward modeling (`narcissus.images.five_band`) ------------
if GENERATE is not None:
    _gen_cfg = dict(GENERATE, set_dir=SET_DIR, bg=BG)
    _gen_cfg.setdefault("arms", ARMS)
    _gen_cfg.setdefault("shear_amplitude", SHEAR_AMPLITUDE)
    if STAGE is not None:
        _gen_cfg.setdefault("kit_dir", SET_DIR)
        _gen_cfg.setdefault("residual_prior", f"{SET_DIR}/kit/residual_prior.npz")
        _gen_cfg.setdefault("delivered", f"{SET_DIR}/kit/cosmic_rays.npz")
        _gen_cfg.setdefault("val_stars_path", f"{SET_DIR}/kit/trial/val.npz")
        _gen_cfg.setdefault("dust_map", f"{SET_DIR}/aux/sfd_ebv.fits")
        if BG == "real":
            _gen_cfg.setdefault("real_dir", f"{SET_DIR}/real")
            _gen_cfg.setdefault("gaia_cat", f"{SET_DIR}/aux/gaia_dr3_colours_unions.h5")
            if _EXTRA_STAGE_BANDS:
                _gen_cfg.setdefault("bands", _EXTRA_STAGE_BANDS)
        else:
            if _EXTRA_STAGE_BANDS:
                _gen_cfg.setdefault("real_dir", f"{SET_DIR}/real/tiles")
                _gen_cfg.setdefault("donors_csv", f"{SET_DIR}/donors.csv")
                _gen_cfg.setdefault("bands", _EXTRA_STAGE_BANDS)
            if bool(_gen_cfg.get("bright_stars", True)):
                _gen_cfg.setdefault("gaia_cat", f"{SET_DIR}/aux/gaia_dr3_colours_unions.h5")
    if BG == "real":
        _gen_cfg.setdefault("uninjected", f"{SET_DIR}/uninjected/{{pair}}")
        _gen_cfg.setdefault("bands", [b for b in re.split("[,/]", BANDS) if b != "r"])
        if REAL_AUX:
            _gen_cfg.setdefault("gaia_cat", f"{REAL_AUX}/gaia_dr3_unions.h5")
            _gen_cfg.setdefault("dust_map", f"{REAL_AUX}/sfd_ebv.fits")
        elif IMSIM.get("dust_map"):
            _gen_cfg.setdefault("dust_map", IMSIM["dust_map"])
    elif BG == "twin":
        if REAL_AUX:
            _gen_cfg.setdefault("dust_map", f"{REAL_AUX}/sfd_ebv.fits")
        elif IMSIM.get("dust_map"):
            _gen_cfg.setdefault("dust_map", IMSIM["dust_map"])
    _GEN_YAML = yaml.safe_dump(_gen_cfg, sort_keys=True)
    _BRIGHT_STARS_OUT = (
        [f"{SET_DIR}/bright_stars/{{pair}}.npz"]
        if BG in ("synthetic", "twin") and bool(_gen_cfg.get("bright_stars", True))
        else []
    )
    # What a simulated sky needs beside its images; a real one has the survey's.
    _SKY_FILES = [] if BG == "real" else [
        f"{SET_DIR}/gaia/{{pair}}/gaia_stars.npz",
        f"{SET_DIR}/gaia/{{pair}}/gaia_binaries.npz",
        f"{SET_DIR}/gaia/{{pair}}/gaia_dr4.h5",
        f"{SET_DIR}/dust/{{pair}}.fits",
    ]
    _STAGE_DEP = [f"{SET_DIR}/staged.json"] if STAGE is not None else []

    rule im_generate_config:
        """Materialise ``generate_config.yaml`` (tracked in ``params:`` so edits retrigger)."""
        localrule: True
        output:
            cfg=f"{OUTPUT_DIR}/generate_config.yaml",
        params:
            content=lambda wc: _GEN_YAML,
        run:
            os.makedirs(os.path.dirname(output.cfg), exist_ok=True)
            with open(output.cfg, "w") as fh:
                fh.write(params.content)

    rule im_generate:
        """Draw one five-band pair into ``set_dir`` via ``narcissus.images.five_band``."""
        input:
            cfg=f"{OUTPUT_DIR}/generate_config.yaml",
            block=f"{SET_DIR}/blocks/{{pair}}.json",
            staged=_STAGE_DEP,
            uninjected=(
                [f"{SET_DIR}/uninjected/{{pair}}/COMPLETE.json"]
                if BG == "real" and MEASURE else []
            ),
        output:
            arms=f"{SET_DIR}/images/{{pair}}/arms.txt",
            truth=f"{SET_DIR}/truth/{{pair}}.npz",
            bright_stars=_BRIGHT_STARS_OUT,
            simulated_sky=_SKY_FILES,
        params:
            sp_commit="" if _SP_HEAD == "unknown" else _SP_HEAD,
        threads: GENERATE_THREADS
        resources:
            runtime=180,
            mem_mb=60000,
        container:
            GENERATE_SIF
        shell:
            "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
            "JAX_PLATFORMS=cpu XLA_FLAGS='--xla_cpu_multi_thread_eigen=false' "
            "SHAPEPIPE_COMMIT={params.sp_commit:q} "
            "python -m sp_validation.image_sims.generate {input.cfg} "
            "--pairs {wildcards.pair} -j {threads}"


# --- ShapePipe `edge` measurement (`sp run`) ------------------------------
if MEASURE:
    _RUN_JSON, _RUN_CFG_YAML = _run_metadata_payloads()

    rule im_run_metadata:
        """Record ShapePipe and ``sp_validation`` provenance for ``score.py``."""
        localrule: True
        output:
            run_json=f"{RUN_DIR}/run.json",
            run_cfg=f"{RUN_DIR}/config.yaml",
        params:
            run_json_content=lambda wc: _RUN_JSON,
            run_cfg_content=lambda wc: _RUN_CFG_YAML,
        run:
            os.makedirs(os.path.dirname(output.run_json), exist_ok=True)
            with open(output.run_json, "w") as fh:
                fh.write(params.run_json_content)
            with open(output.run_cfg, "w") as fh:
                fh.write(params.run_cfg_content)

    def _sp_inputs(wc):
        if GENERATE is None:
            return []
        return [
            f"{SET_DIR}/images/{wc.pair}/arms.txt",
            *(f.format(pair=wc.pair) for f in _SKY_FILES),
        ]

    rule im_shapepipe_config:
        """Write ShapePipe ``edge`` ``run.yaml`` and ``tiles.txt`` (tracked in ``params:``)."""
        localrule: True
        input:
            block=f"{SET_DIR}/blocks/{{pair}}.json",
            drawn=_sp_inputs,
        output:
            sp_config=f"{RUN_DIR}/out/{{pair}}_{{first_tile}}_{{shear}}/run.yaml",
            tile_list=f"{RUN_DIR}/out/{{pair}}_{{first_tile}}_{{shear}}/tiles.txt",
        params:
            sp_yaml=lambda wc: yaml.safe_dump(
                _build_shapepipe_config(wc.pair, wc.shear, wc.first_tile),
                sort_keys=False,
            ),
            tiles=lambda wc: TASK_TILES[(wc.pair, wc.first_tile)],
            bands=[b.strip() for b in re.split("[,/]", BANDS or "r")],
        run:
            out_dir = os.path.dirname(output.sp_config)
            os.makedirs(out_dir, exist_ok=True)
            with open(input.block) as fh:
                tile_list = _tile_list(json.load(fh), params.tiles, params.bands)
            with open(output.tile_list, "w") as fh:
                fh.write(tile_list)
            with open(output.sp_config, "w") as fh:
                fh.write(params.sp_yaml)

    rule im_shapepipe:
        """Run ShapePipe ``edge`` (``sp run``) on one 2-tile chunk and shear."""
        input:
            sp_config=f"{RUN_DIR}/out/{{pair}}_{{first_tile}}_{{shear}}/run.yaml",
            tile_list=f"{RUN_DIR}/out/{{pair}}_{{first_tile}}_{{shear}}/tiles.txt",
        output:
            complete=f"{RUN_DIR}/out/{{pair}}_{{first_tile}}_{{shear}}/COMPLETE.json",
        params:
            sp_bin=f"{SHAPEPIPE_REPO}/workflow/bin/sp",
            sp_args=SP_ARGS,
        threads: SP_THREADS
        resources:
            runtime=240,
            mem_mb=lambda wc, threads: max(30000, threads * 7500),
        shell:
            "ulimit -Su hard; "
            "unset PYTHONPATH APPTAINERENV_PYTHONPATH; "
            "if [ -n \"${{SLURM_JOB_ID:-}}\" ] && [ -z \"${{SLURM_TMPDIR:-}}\" ] && [ -d /scratch ]; then "
            "  export SLURM_TMPDIR=\"/scratch/$USER/$SLURM_JOB_ID/sp-{wildcards.pair}-{wildcards.first_tile}-{wildcards.shear}\"; "
            "fi; "
            "{params.sp_bin} run -c {input.sp_config} {params.sp_args}"

    if BG == "real":

        rule im_uninjected:
            """Run ShapePipe on the real images before anything is injected.

            The injection reads its PSF models and zero points, and from ``kept/`` the
            exposures' WCS refined on Gaia and the Subaru coadds' offsets, which ShapePipe
            has only while it runs.
            """
            input:
                block=f"{SET_DIR}/blocks/{{pair}}.json",
                staged=[f"{SET_DIR}/staged.json"] if STAGE is not None else [],
            output:
                complete=f"{SET_DIR}/uninjected/{{pair}}/COMPLETE.json",
            params:
                out=f"{SET_DIR}/uninjected/{{pair}}",
                sp_yaml=lambda wc: yaml.safe_dump(
                    _real_images_config(
                        f"uninjected_{wc.pair}", f"{SET_DIR}/uninjected/{wc.pair}", REAL_DIR
                    ) | {"clean": False, "shards": {"publish_exp": True}},
                    sort_keys=False,
                ),
                sp_bin=f"{SHAPEPIPE_REPO}/workflow/bin/sp",
                sp_args=SP_ARGS,
            threads: SP_THREADS
            resources:
                runtime=240,
                mem_mb=lambda wc, threads: max(30000, threads * 7500),
            run:
                os.makedirs(params.out, exist_ok=True)
                with open(input.block) as fh, open(f"{params.out}/tiles.txt", "w") as out:
                    out.writelines(f"{t}\n" for t in json.load(fh)["tiles"])
                with open(f"{params.out}/run.yaml", "w") as fh:
                    fh.write(params.sp_yaml)
                shell(f"{SPV_REPO}/workflow/scripts/uninjected.sh" " {params.sp_bin} {params.out} {params.sp_args}")


# --- scoring (`sp_validation.image_sims.score`) ---------------------------
def _mbias_cli_args():
    parts = [
        f"--set {shlex.quote(SET_DIR)}",
        f"--run {shlex.quote(RUN_DIR)}",
        f"--by {shlex.quote(SCORE_BY)}",
        f"--shear-amplitude {SHEAR_AMPLITUDE}",
        f"--z-match {shlex.quote(Z_MATCH)}",
        f"--star-mask {shlex.quote('none' if BG == 'real' else STAR_MASK)}",
    ]
    if BG == "real" or not STAR_LIGHT:
        parts.append("--no-star-light")
    if R_LIMIT is not None:
        parts.append(f"--r-limit {float(R_LIMIT)}")
    else:
        parts.append("--no-r-limit")
    if not RESPONSE_CELLS:
        parts.append("--no-response-cells")
    if BG in ("real", "twin"):
        parts.append("--matched-only")
    if BG == "real" and MEASURE:
        parts.append(f"--uninjected-dir {shlex.quote(f'{SET_DIR}/uninjected')}")
    elif BG == "twin":
        parts.append(f"--uninjected-dir {shlex.quote(f'{RUN_DIR}/out')}")
    if AGAINST_RUN_DIR:
        parts.append(f"--against {shlex.quote(AGAINST_RUN_DIR)}")
    if IMSIM["pairs"] is not None:
        parts.append("--pairs " + " ".join(shlex.quote(p) for p in PAIRS))
    if TILES_FILTER:
        parts.append("--tiles " + " ".join(shlex.quote(t) for t in TILES_FILTER))
    if Z_BIN_EDGES:
        parts.append("--z-bin-edges " + " ".join(str(e) for e in Z_BIN_EDGES))
    return " ".join(parts)


rule im_mbias:
    """Score multiplicative and additive shear bias with pair and 5'-cell jackknife errors."""
    input:
        completes=SP_COMPLETES if MEASURE else [],
        metadata=[f"{RUN_DIR}/run.json", f"{RUN_DIR}/config.yaml"] if MEASURE else [],
        mask=os.path.join(SPV_REPO, MASK_CONFIG),
    output:
        results=f"{OUTPUT_DIR}/results/m_bias_results.yaml",
        json=f"{OUTPUT_DIR}/results/score.json",
        text=f"{OUTPUT_DIR}/results/score.txt",
    params:
        cli_args=lambda wc: _mbias_cli_args(),
    threads: SCORE_THREADS
    resources:
        runtime=120,
        mem_mb=40000,
    container:
        SIF
    shell:
        "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        "python {SPV_REPO}/workflow/scripts/im_mbias.py "
        "{params.cli_args} --mask {input.mask} -j {threads} "
        "--json {output.json} --text {output.text} -o {output.results}"
