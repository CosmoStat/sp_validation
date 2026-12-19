"""A directory product packs into one tar and reads back the same."""

from sp_validation import bundle


def _product(root):
    (root / "catalogs" / "calibrated").mkdir(parents=True)
    (root / "catalogs" / "calibrated" / "hats.properties").write_text("a=1\n")
    (root / "nz.txt").write_text("0 1\n")


def test_a_packed_product_reads_back_and_packs_the_same_bytes(tmp_path):
    first, second = tmp_path / "first.tar", tmp_path / "second.tar"
    for out in (first, second):
        with bundle.writing(out) as directory:
            _product(directory)
    assert first.read_bytes() == second.read_bytes()
    with bundle.reading(first) as directory:
        assert (directory / "nz.txt").read_text() == "0 1\n"
    props = "catalogs/calibrated/hats.properties"
    with bundle.reading(first, members=[props]) as directory:
        assert (directory / props).read_text() == "a=1\n"
        assert not (directory / "nz.txt").exists()


def test_a_member_is_copied_out_of_either_form(tmp_path):
    packed, plain = tmp_path / "p.tar", tmp_path / "plain"
    with bundle.writing(packed) as directory:
        _product(directory)
    with bundle.writing(plain) as directory:
        _product(directory)
    for product in (packed, plain):
        out = tmp_path / f"{product.name}.txt"
        bundle.main([str(product), "nz.txt", str(out)])
        assert out.read_text() == "0 1\n"
