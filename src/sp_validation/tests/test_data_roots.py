import os
import sys
import types
from pathlib import Path

import pytest
import yaml

from sp_validation import data_roots


def _roots_file(tmp_path, **roots):
    path = tmp_path / "roots.yaml"
    path.write_text(yaml.safe_dump(roots))
    return path


def test_first_existing_directory_wins(tmp_path):
    here = tmp_path / "here"
    here.mkdir()
    roots = _roots_file(tmp_path, data=[str(tmp_path / "absent"), str(here)])
    assert data_roots.expand("${data}/nz.txt", roots) == f"{here}/nz.txt"


def test_unreadable_parent_or_dir_falls_through(tmp_path):
    """An unreadable parent or candidate directory must skip to the next entry."""
    if os.geteuid() == 0:
        pytest.skip("root bypasses POSIX chmod 000 permissions")
    locked_parent = tmp_path / "locked_parent"
    hidden_child = locked_parent / "data"
    hidden_child.mkdir(parents=True)
    locked_dir = tmp_path / "locked_dir"
    locked_dir.mkdir()
    fallback = tmp_path / "fallback"
    fallback.mkdir()
    locked_parent.chmod(0o000)
    locked_dir.chmod(0o000)
    try:
        roots = _roots_file(
            tmp_path,
            imsim=[str(hidden_child), str(locked_dir), str(fallback)],
        )
        assert data_roots.expand("${imsim}/exp_psf", roots) == f"{fallback}/exp_psf"
    finally:
        locked_parent.chmod(0o700)
        locked_dir.chmod(0o700)


def test_inaccessible_candidate_falls_through_when_access_denied(tmp_path, monkeypatch):
    """Even under root (e.g. Docker CI), os.access denial skips to the next root."""
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    real_access = os.access
    monkeypatch.setattr(
        os,
        "access",
        lambda p, mode: False if str(p) == str(first) else real_access(p, mode),
    )
    roots = _roots_file(tmp_path, imsim=[str(first), str(second)])
    assert data_roots.expand("${imsim}/fields", roots) == f"{second}/fields"


def test_environment_overrides_file(tmp_path, monkeypatch):
    roots = _roots_file(tmp_path, data=[str(tmp_path)])
    monkeypatch.setenv("SPV_ROOT_DATA", "/elsewhere")
    data_roots.roots.cache_clear()
    assert data_roots.expand("${data}/nz.txt", roots) == "/elsewhere/nz.txt"
    data_roots.roots.cache_clear()


def test_unresolved_and_undeclared_tokens_stay(tmp_path):
    roots = _roots_file(tmp_path, data=[str(tmp_path / "absent")])
    config = {"a": ["${data}/x", "${other}/y", "{version}"], "n": 3}
    assert data_roots.expand(config, roots) == {
        "a": ["${data}/x", "${other}/y", "{version}"],
        "n": 3,
    }


def test_repo_configs_load():
    root = data_roots.ROOTS_FILE.parents[1]
    catalogues = data_roots.load_yaml(root / "cosmo_val" / "cat_config.yaml")
    redshift = catalogues["SP_v2.0.0"]["shear"]["redshift_path"]
    assert redshift.endswith("/v2.0.0/nz/nz_tomo.txt")


class FakeVault:
    """A vos.Client over a local directory standing in for the vault."""

    def __init__(self, root):
        self.root = root

    def _path(self, uri):
        return self.root / uri.removeprefix("vos:")

    def isdir(self, uri):
        return self._path(uri).is_dir()

    def get_node(self, uri, limit=None, force=False):
        children = [
            types.SimpleNamespace(name=p.name, isdir=p.is_dir)
            for p in sorted(self._path(uri).iterdir())
        ]
        return types.SimpleNamespace(node_list=children)

    def copy(self, uri, dest):
        Path(dest).write_bytes(self._path(uri).read_bytes())


def test_vos_root_resolves_and_fetches_once(tmp_path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / "rel/catalogs/calibrated/dataset").mkdir(parents=True)
    (vault / "rel/catalogs/calibrated/dataset/Npix=1.parquet").write_text("p")
    (vault / "rel/nz").mkdir()
    (vault / "rel/nz/nz_tomo.txt").write_text("nz")
    fake = types.ModuleType("vos")
    fake.Client = lambda **_: FakeVault(vault)
    monkeypatch.setitem(sys.modules, "vos", fake)
    monkeypatch.setattr(data_roots, "CACHE", tmp_path / "cache")
    roots = _roots_file(tmp_path, rel=[str(tmp_path / "absent"), "vos:rel"])
    config = data_roots.expand(
        {"shear": "${rel}/catalogs/calibrated", "nz": "${rel}/nz/nz_tomo.txt"}, roots
    )
    assert config["nz"] == "vos:rel/nz/nz_tomo.txt"
    local = data_roots.localise(config)
    assert Path(local["nz"]).read_text() == "nz"
    part = Path(local["shear"]) / "dataset/Npix=1.parquet"
    assert part.read_text() == "p"
    (vault / "rel/nz/nz_tomo.txt").write_text("changed")
    assert Path(data_roots.local(config["nz"])).read_text() == "nz"
    assert data_roots.local("/a/local/path") == "/a/local/path"


def test_leakage_scale_params_tolerate_unresolved_nz_root():
    """Unresolved ``${candide_n17}`` in ``nz.dndz.path`` must not raise KeyError
    when formatting ``{pipeline}`` on machines outside candide."""
    from sp_validation.cosmo_val.psf_systematics import PSFSystematicsMixin

    stub = types.SimpleNamespace(
        cc={
            "paths": {"output": "/tmp/out"},
            "nz": {"dndz": {"path": "${candide_n17}/nz/dndz_{pipeline}_A.txt"}},
            "SP_v2.0.0": {
                "pipeline": "SP",
                "shear": {
                    "path": "/data/calibrated",
                    "e1_col": "e1",
                    "e2_col": "e2",
                    "w_col": "w_des",
                },
                "star": {
                    "path": "/data/psf",
                    "ra_col": "RA",
                    "dec_col": "Dec",
                    "e1_col": "e1",
                    "e2_col": "e2",
                },
            },
        },
        theta_min=1.0,
        theta_max=250.0,
        nbins=20,
        npatch=100,
    )
    params = PSFSystematicsMixin.set_params_leakage_scale(stub, "SP_v2.0.0")
    assert params["dndz_path"] == "${candide_n17}/nz/dndz_SP_A.txt"
