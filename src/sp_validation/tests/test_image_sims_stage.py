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


def test_each_pair_takes_its_own_galaxies_inside_skills():
    half = list(np.linspace(1.2, 2.0, 100))
    patches = np.array(stage.skills_patches(half))
    assert len(np.unique(patches, axis=0)) == 100
    ra, dec = patches.T
    assert (np.abs(dec) + half <= 4.5 + 1e-3).all()
    w_ra = half / np.cos(np.radians(np.abs(dec) + half))
    assert (ra - w_ra >= 211.5 - 1e-3).all() and (ra + w_ra <= 223.5 + 1e-3).all()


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
        imsim / "donors",
        vault / "tiles_DR6",
        vault / "pitcairn",
        vault / "flags",
        vault / "weights",
        vault / "whigs" / "stack_images_CFIS_scheme",
        vault / "wishes_1" / "coadd_gold",
        vault / "panstarrs" / "DR4gold" / "resamp",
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
    (aux_remote / "frostz_bundle-v4-own.npz").write_bytes(frostz_bytes)
    dust_bytes = b"SFD_EBV"
    (aux_remote / "sfd_ebv.fits").write_bytes(dust_bytes)
    (imsim / "donors" / "final_cat-204.240.hdf5").write_bytes(b"DONOR_HDF5")

    _make_tile_fits(vault / "tiles_DR6" / "CFIS.204.240.r.fits", ["2332724"])
    (vault / "tiles_DR6" / "CFIS.204.240.r.weight.fits.fz").write_bytes(b"R_WEIGHT")
    (vault / "whigs" / "stack_images_CFIS_scheme" / "calexp-CFIS_204_240.fits").write_bytes(b"HSC_G")
    (vault / "wishes_1" / "coadd_gold" / "WISHES.204.240.z.fits").write_bytes(b"HSC_Z")
    (vault / "panstarrs" / "DR4gold" / "resamp" / "PSS.DR4gold.204.240.z.fits").write_bytes(b"PS_Z2")
    (vault / "panstarrs" / "DR4gold" / "resamp" / "PSS.DR4gold.204.240.z.weight.fits").write_bytes(b"PS_Z2_W")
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
                "frostz_bundle-v4-own.npz": (
                    f"{base}/public/frostz_bundle-v4-own.npz",
                    hashlib.md5(frostz_bytes).hexdigest(),
                ),
                "sfd_ebv.fits": (
                    f"{base}/public/sfd_ebv.fits",
                    hashlib.md5(dust_bytes).hexdigest(),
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
                "bright_stars": False,
                "fetch_stars": False,
                "bands": ["g", "z", "z2", "u"],  # u is absent -> skipped gracefully
                "workers": 2,
                "cert": str(tmp_path / "no-cert.pem"),
            }
        )
    finally:
        server.shutdown()
        server.server_close()

    assert (set_dir / "staged.json").is_file()
    assert manifest["exposures"] == ["2332724"]
    assert manifest["tile_bands"] == {"204.240": ["r", "g", "z", "z2"]}
    block = json.loads((set_dir / "blocks" / "00.json").read_text())
    assert block["tiles"] == ["204.240"]
    assert block["donor"] == "204.240"
    assert block["bands"] == ["g", "z", "z2"]
    assert block["tile_exposures"] == {"204.240": ["2332724"]}
    assert block["tile_bands"] == {"204.240": ["r", "g", "z", "z2"]}
    assert len(block["rms"]["2332724"]) == 2
    assert block["rms"]["2332724"][0] == pytest.approx(12.5, abs=2.5)
    assert block["white_rms"]["2332724"] == pytest.approx([12.5, 12.5], rel=0.05)
    assert len(block["exposure_corners"]["2332724"]) == 8

    kit_exp = np.load(set_dir / "kit" / "exp" / "2332724.npz")
    assert set(kit_exp.files) >= {"heads", "flag", "psf0", "psf1"}
    assert (set_dir / "real" / "exposures" / "2332724p.fits.fz").is_file()
    assert (set_dir / "real" / "exposures" / "2332724p.weight.fits.fz").is_file()
    assert (set_dir / "real" / "tiles" / "CFIS.204.240.r.fits").is_file()
    assert (set_dir / "real" / "tiles" / "calexp-CFIS_204_240.fits").is_file()
    assert (set_dir / "real" / "tiles" / "WISHES.204.240.z.fits").is_file()
    assert (set_dir / "real" / "tiles" / "PSS.DR4gold.204.240.z.fits").is_file()
    assert (set_dir / "aux" / "frostz_bundle-v4-own.npz").is_file()
    assert (set_dir / "aux" / "sfd_ebv.fits").is_file()
    assert (set_dir / "donors" / "final_cat-204.240.hdf5").is_file()
    assert "00,204.240," in (set_dir / "donors.csv").read_text()


def test_build_donor_catalogue_from_r_coadd(tmp_path):
    """Fallback donor catalogue builder extracts sources with all 7 required columns."""
    import h5py

    rng = np.random.default_rng(7)
    img = rng.normal(0.0, 1.0, size=(128, 128)).astype(np.float32)
    yy, xx = np.mgrid[0:128, 0:128]
    for cx, cy, amp in ((32.0, 32.0, 200.0), (84.0, 90.0, 150.0)):
        img += amp * np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0**2))
    hdr = fits.Header()
    hdr["CTYPE1"] = "RA---TAN"
    hdr["CTYPE2"] = "DEC--TAN"
    hdr["CRVAL1"] = 207.25
    hdr["CRVAL2"] = 38.5
    hdr["CRPIX1"] = 64.0
    hdr["CRPIX2"] = 64.0
    hdr["CD1_1"] = -5.19e-5
    hdr["CD1_2"] = 0.0
    hdr["CD2_1"] = 0.0
    hdr["CD2_2"] = 5.19e-5
    hdr["PHOTZP"] = 30.0
    r_path = tmp_path / "CFIS.207.257.r.fits"
    fits.PrimaryHDU(img, header=hdr).writeto(r_path)

    out_h5 = tmp_path / "final_cat-207.257.hdf5"
    stage.build_donor_catalogue_from_r_coadd(r_path, out_h5)
    with h5py.File(out_h5) as hf:
        expected = {"NUMBER", "XWIN_WORLD", "YWIN_WORLD", "MAG_AUTO", "FLUX_RADIUS", "FLAGS", "SNR_WIN"}
        assert set(hf.keys()) == expected
        assert len(hf["NUMBER"]) == 2
        assert np.all(np.isfinite(hf["XWIN_WORLD"][:]))
        assert np.all(np.isfinite(hf["YWIN_WORLD"][:]))
        assert np.all(hf["FLUX_RADIUS"][:] > 1.5) and np.all(hf["FLUX_RADIUS"][:] < 3.5)
        assert np.all(hf["SNR_WIN"][:] > 50.0)
        assert np.all(hf["FLAGS"][:] == 0)


def test_kit_cosmic_rays_pin_and_stale_cache_replacement(tmp_path):
    """Versioned cosmic_rays pin keeps legacy name intact and replaces stale cached copies on MD5 mismatch."""
    remote_name, expected_md5 = stage.KIT_FILES["cosmic_rays.npz"]
    assert remote_name != "cosmic_rays.npz"
    assert len(expected_md5) == 32

    srv_root = tmp_path / "srv"
    srv_root.mkdir()
    old_bytes = b"OLD_COSMIC_RAY_LIBRARY"
    new_bytes = b"NEW_UNCAPPED_COSMIC_RAY_LIBRARY"
    new_md5 = hashlib.md5(new_bytes).hexdigest()
    (srv_root / remote_name).write_bytes(new_bytes)

    def handler(*a, **kw):
        return _RangeHandler(*a, directory=str(srv_root), **kw)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/{remote_name}"
        # 1. Remote download replaces stale regular file when MD5 mismatches.
        dest_file = tmp_path / "run_http" / "kit" / "cosmic_rays.npz"
        dest_file.parent.mkdir(parents=True)
        dest_file.write_bytes(old_bytes)
        stage.download_file(url, dest_file, cert=None, expected_md5=new_md5)
        assert dest_file.read_bytes() == new_bytes

        # 2. Remote download replaces stale symlink without modifying the old symlink target.
        legacy_target = tmp_path / "legacy_cosmic_rays.npz"
        legacy_target.write_bytes(old_bytes)
        dest_link = tmp_path / "run_link" / "kit" / "cosmic_rays.npz"
        dest_link.parent.mkdir(parents=True)
        dest_link.symlink_to(legacy_target)
        stage.download_file(url, dest_link, cert=None, expected_md5=new_md5)
        assert not dest_link.is_symlink()
        assert dest_link.read_bytes() == new_bytes
        assert legacy_target.read_bytes() == old_bytes

        # 3. Local mirror symlink replaces stale file/symlink/dangling symlink when MD5 matches.
        local_new = tmp_path / "mirror" / "kit" / remote_name
        local_new.parent.mkdir(parents=True)
        local_new.write_bytes(new_bytes)

        for label, setup in (
            ("file", lambda p: p.write_bytes(old_bytes)),
            ("stale_link", lambda p: p.symlink_to(legacy_target)),
            ("dangling_link", lambda p: p.symlink_to(tmp_path / "missing.npz")),
        ):
            dest = tmp_path / f"local_{label}" / "kit" / "cosmic_rays.npz"
            dest.parent.mkdir(parents=True)
            setup(dest)
            out, src = stage._symlink_or_download(
                local_new, url, dest, remote_only=False, cert=None, expected_md5=new_md5
            )
            assert out == dest and dest.is_symlink() and dest.resolve() == local_new.resolve()
            assert src == str(local_new.resolve())
            assert dest.read_bytes() == new_bytes

        # 4. Local mirror with mismatched MD5 falls back to verified HTTP download.
        bad_local = tmp_path / "bad_mirror" / remote_name
        bad_local.parent.mkdir(parents=True)
        bad_local.write_bytes(old_bytes)
        dest_fb = tmp_path / "fallback" / "kit" / "cosmic_rays.npz"
        _, src = stage._symlink_or_download(
            bad_local, url, dest_fb, remote_only=False, cert=None, expected_md5=new_md5
        )
        assert src == url and dest_fb.read_bytes() == new_bytes
    finally:
        server.shutdown()
        server.server_close()
