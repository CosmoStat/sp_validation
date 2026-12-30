"""Tests for self-staging image-simulation inputs (:mod:`sp_validation.image_sims.stage`)."""

from __future__ import annotations

import hashlib
import http.server
import json
import tarfile
import threading
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from sp_validation.image_sims import stage


def _make_tile_fits(path: Path, exposures: list[str]) -> None:
    hdu = fits.PrimaryHDU(np.zeros((8, 8), dtype=np.float32))
    for exp in exposures:
        hdu.header.add_history(f"SWARP input {exp}p.fits")
    hdu.writeto(path, overwrite=True)


def _make_exposure_fits(img_path: Path, flag_path: Path) -> None:
    rng = np.random.default_rng(42)
    img_hdus = [fits.PrimaryHDU()]
    flg_hdus = [fits.PrimaryHDU()]
    for ccd in range(2):
        hdr = fits.Header()
        hdr["CTYPE1"] = "RA---TAN"
        hdr["CTYPE2"] = "DEC--TAN"
        hdr["CRVAL1"] = 204.2 + 0.1 * ccd
        hdr["CRVAL2"] = 30.0
        hdr["CRPIX1"] = 1024.0
        hdr["CRPIX2"] = 2306.0
        hdr["CD1_1"] = -5.19e-5
        hdr["CD1_2"] = 0.0
        hdr["CD2_1"] = 0.0
        hdr["CD2_2"] = 5.19e-5
        hdr["PHOTZP"] = 30.0
        data = rng.normal(500.0, 12.5, size=(64, 64)).astype(np.float32)
        flag = np.zeros((64, 64), dtype=np.uint8)
        img_hdus.append(fits.ImageHDU(data, header=hdr))
        flg_hdus.append(fits.ImageHDU(flag, header=hdr))
    fits.HDUList(img_hdus).writeto(img_path, overwrite=True)
    fits.HDUList(flg_hdus).writeto(flag_path, overwrite=True)


def _make_psf_tar(tar_path: Path, exp: str) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for ccd in range(2):
            p = tar_path.parent / f"star_split_ratio_80-{exp}-{ccd}.psf"
            p.write_bytes(f"PSF-CCD-{ccd}".encode())
            tf.add(p, arcname=p.name)
            p.unlink()


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start_s, end_s = rng.removeprefix("bytes=").split("-")
            start = int(start_s)
            end = min(int(end_s), len(data) - 1) if end_s else len(data) - 1
            chunk = data[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


def test_normalize_pairs_and_tile_centre():
    assert stage.normalize_pairs({"tiles": ["204.240", "205.240", "206.240"]}) == {
        "00": ["204.240", "205.240"],
        "01": ["206.240"],
    }
    assert stage.normalize_pairs({"pairs": {"p0": ["204.240"]}}) == {"p0": ["204.240"]}
    ra, dec = stage.tile_centre("204.240")
    assert dec == pytest.approx(30.0)
    assert ra == pytest.approx(102.0 / np.cos(np.radians(30.0)))
    # MegaCam DATASEC=[33:2080, 1:4612] trims y from 0 (not center-cropped) and x from 32.
    raw = np.zeros((4644, 2112), dtype=np.int16)
    raw[0, 32] = 7
    raw[4611, 2079] = 9
    trimmed = stage._trim_ccd_array(raw)
    assert trimmed.shape == (4612, 2048)
    assert trimmed[0, 0] == 7 and trimmed[4611, 2047] == 9


def test_stage_inputs_from_empty_dir_over_http(tmp_path, monkeypatch):
    """End-to-end self-staging from an empty directory using only HTTP sources."""
    srv_root = tmp_path / "remote"
    vault = srv_root / "cfis"
    imsim = vault / "weak_lensing" / "ShapePipe" / "image-sims"
    kit_remote = imsim / "kit"
    skills_remote = imsim / "skills"
    aux_remote = srv_root / "public"
    for d in (
        kit_remote,
        skills_remote,
        aux_remote,
        vault / "tiles_DR6",
        vault / "pitcairn",
        vault / "flags",
        vault / "weights",
        vault / "whigs" / "stack_images_CFIS_scheme",
        vault / "wishes_1" / "coadd_gold",
        imsim / "exp_psf",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Populate mock remote kit & skills files and compute MD5s.
    kit_spec = {}
    for rel, (rname, _) in stage.KIT_FILES.items():
        p = kit_remote / rname
        content = f"kit:{rname}".encode()
        p.write_bytes(content)
        kit_spec[rel] = (rname, hashlib.md5(content).hexdigest())
    (skills_remote / "skills_v07Ds_input_part0.feather").write_bytes(b"FEATHER0")
    frostz_bytes = b"FROSTZ"
    (aux_remote / "frostz_bundle-v3-own.npz").write_bytes(frostz_bytes)

    _make_tile_fits(vault / "tiles_DR6" / "CFIS.204.240.r.fits", ["2332724"])
    (vault / "whigs" / "stack_images_CFIS_scheme" / "calexp-CFIS_204_240.fits").write_bytes(b"HSC_G")
    (vault / "wishes_1" / "coadd_gold" / "WISHES.204.240.z.fits").write_bytes(b"HSC_Z")
    _make_exposure_fits(
        vault / "pitcairn" / "2332724p.fits.fz",
        vault / "flags" / "2332724p.flag.fits.fz",
    )
    (vault / "weights" / "2332724p.weight.fits.fz").write_bytes(b"WEIGHT")
    _make_psf_tar(imsim / "exp_psf" / "2332724.tar", "2332724")

    def handler(*a, **kw):
        return _RangeHandler(*a, directory=str(srv_root), **kw)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        monkeypatch.setattr(stage, "VAULT", f"{base}/cfis")
        monkeypatch.setattr(
            stage, "IMSIM_VAULT", f"{base}/cfis/weak_lensing/ShapePipe/image-sims"
        )
        monkeypatch.setattr(stage, "KIT_FILES", kit_spec)
        monkeypatch.setattr(
            stage,
            "PUBLIC_AUX",
            {
                "frostz_bundle-v3-own.npz": (
                    f"{base}/public/frostz_bundle-v3-own.npz",
                    hashlib.md5(frostz_bytes).hexdigest(),
                ),
            },
        )
        set_dir = tmp_path / "empty_run" / "set"
        manifest = stage.stage_inputs(
            {
                "set_dir": str(set_dir),
                "tiles": ["204.240"],
                "remote_only": True,
                "skills_parts": 1,
                "keep_real_exposures": True,
                "bands": ["g", "z", "u"],  # u is absent -> skipped gracefully
                "workers": 2,
                "cert": str(tmp_path / "no-cert.pem"),
            }
        )
    finally:
        server.shutdown()
        server.server_close()

    assert (set_dir / "staged.json").is_file()
    assert manifest["exposures"] == ["2332724"]
    assert manifest["tile_bands"] == {"204.240": ["r", "g", "z"]}
    block = json.loads((set_dir / "blocks" / "00.json").read_text())
    assert block["tiles"] == ["204.240"]
    assert block["tile_exposures"] == {"204.240": ["2332724"]}
    assert block["tile_bands"] == {"204.240": ["r", "g", "z"]}
    assert len(block["rms"]["2332724"]) == 2
    assert block["rms"]["2332724"][0] == pytest.approx(12.5, abs=2.5)
    assert len(block["exposure_corners"]["2332724"]) == 8

    kit_exp = np.load(set_dir / "kit" / "exp" / "2332724.npz")
    assert set(kit_exp.files) >= {"heads", "flag", "psf0", "psf1"}
    assert (set_dir / "real" / "exposures" / "2332724p.fits.fz").is_file()
    assert (set_dir / "real" / "exposures" / "2332724p.weight.fits.fz").is_file()
    assert (set_dir / "real" / "tiles" / "calexp-CFIS_204_240.fits").is_file()
    assert (set_dir / "real" / "tiles" / "WISHES.204.240.z.fits").is_file()
    assert (set_dir / "aux" / "frostz_bundle-v3-own.npz").is_file()
