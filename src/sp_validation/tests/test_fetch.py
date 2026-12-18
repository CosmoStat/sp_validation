"""The fetch manifest records every file's hash and checks a checksum list."""

import hashlib
import json
import shutil

import pytest

from sp_validation import fetch


@pytest.fixture
def release(tmp_path):
    product = tmp_path / "v9" / "nz"
    product.mkdir(parents=True)
    (product / "a.txt").write_text("alpha")
    (product / "sub").mkdir()
    (product / "sub" / "b.txt").write_text("beta")
    (tmp_path / "v9" / "other.txt").write_text("gamma")
    lines = [
        f"{hashlib.md5(text.encode()).hexdigest()}  ./{name}"
        for name, text in [
            ("nz/a.txt", "alpha"),
            ("nz/sub/b.txt", "beta"),
            ("other.txt", "gamma"),
        ]
    ]
    (tmp_path / "v9" / "MD5SUMS").write_text("\n".join(lines) + "\n")
    return tmp_path / "v9"


def test_manifest_hashes_every_file(release, tmp_path):
    out = tmp_path / "m.json"
    fetch.main(
        [
            str(release / "nz"),
            "--version",
            "v9",
            "--md5sums",
            str(release / "MD5SUMS"),
            "--out",
            str(out),
        ]
    )
    record = json.loads(out.read_text())
    assert record["version"] == "v9"
    assert record["files"]["sub/b.txt"] == {
        "size": 4,
        "sha256": hashlib.sha256(b"beta").hexdigest(),
    }
    assert set(record["files"]) == {"a.txt", "sub/b.txt"}


def test_single_file(release):
    record = fetch.manifest(str(release / "other.txt"), "v9", str(release / "MD5SUMS"))
    assert set(record["files"]) == {"other.txt"}


def test_changed_bytes_fail(release):
    (release / "nz" / "a.txt").write_text("ALPHA")
    with pytest.raises(SystemExit, match="1 differ"):
        fetch.manifest(str(release / "nz"), "v9", str(release / "MD5SUMS"))


def test_missing_file_fails(release):
    (release / "nz" / "sub" / "b.txt").unlink()
    with pytest.raises(SystemExit, match="1 missing"):
        fetch.manifest(str(release / "nz"), "v9", str(release / "MD5SUMS"))


def test_product_beside_its_checksum_list(release):
    record = fetch.manifest(str(release), "v9", str(release / "MD5SUMS"))
    assert set(record["files"]) >= {"nz/a.txt", "other.txt"}
    (release / "other.txt").write_text("GAMMA")
    with pytest.raises(SystemExit, match="1 differ"):
        fetch.manifest(str(release), "v9", str(release / "MD5SUMS"))


def test_product_reads_a_manifest_and_passes_a_blind_record_through(tmp_path):
    record = tmp_path / "unions.blind.json"
    record.write_text("{}")
    manifest = tmp_path / "blind.json"
    manifest.write_text(json.dumps({"source": str(record)}))
    assert str(fetch.product(manifest)) == str(record)
    assert str(fetch.product(record)) == str(record)


def test_the_selected_option_names_the_release(release, tmp_path):
    """A universe's option gives the release a product is fetched from and
    checked against (catalogue options.yaml: psf_ccd_cut chooses v2.0.0 or
    v2.0.1's star catalogues)."""
    other = tmp_path / "v8"
    shutil.copytree(release, other)
    (other / "nz" / "a.txt").write_text("ALPHA")
    md5 = hashlib.md5(b"ALPHA").hexdigest()
    sums = (other / "MD5SUMS").read_text().splitlines()
    sums[0] = f"{md5}  ./nz/a.txt"
    (other / "MD5SUMS").write_text("\n".join(sums) + "\n")
    options = tmp_path / "options.yaml"
    options.write_text(
        "cut:\n"
        f"  old: {{release: {{root: {other}, version: v8}}}}\n"
        f"  new: {{release: {{root: {release}, version: v9}}}}\n"
    )
    for option, version, alpha in (("old", "v8", b"ALPHA"), ("new", "v9", b"alpha")):
        out = tmp_path / f"{option}.json"
        fetch.main(
            ["nz", "--options", str(options), "--select", f"cut={option}"]
            + ["--out", str(out)]
        )
        record = json.loads(out.read_text())
        assert record["version"] == version
        assert record["files"]["a.txt"]["sha256"] == hashlib.sha256(alpha).hexdigest()
