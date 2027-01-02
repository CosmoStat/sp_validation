"""The CosmoPower-JAX networks the theory evaluates, fetched by checksum.

cloelib reads its networks from ``cloelib/cosmology/emulator-data-jax/`` and, when one
is missing, downloads it from the emulator repository's ``main``, which has moved:
the sigma8 network there no longer matches the bytes the CLOE chains were run and
validated with. :func:`fetch` puts the pinned bytes in :func:`directory`, from the
repository's commit 61144e21 (4 Oct 2026), and refuses any file whose sha256
differs; :func:`use_pinned`, which :mod:`.theory` calls on import, makes cloelib
read those files from there, so a read-only cloelib (an lc environment) works too.
The container build fetches them once into cloelib's own directory::

    python -m sp_validation.cloe.networks
"""

import hashlib
import urllib.request
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/cosmopower-organization/"
    "Euclid-DR1-matter-emulators/61144e21f807a59025b2e4f7aebf2e17f3c86e65/"
    "emulators/lcdm/hmcode"
)
#: file -> sha256: HMcode-2020 + feedback total and cold P(k) and sigma8 (the
#: emulator class cloelib's traced P(k) builds on loads all three), and the linear
#: total and cold P(k) of the ``camb_mead2020`` engine's feedback response.
SHA256 = {
    "lcdm-1mass-nonlinear.npz": "25dfe45bc34ddd8b6d837b5728324f7f8cb9691438c9264c3aef1380c38ee5ac",
    "lcdm-1mass-cb-nonlinear.npz": "f9cc89da412e11b8952ff083ad86dacb7327dfa13591899b32cd607de60d1394",
    "lcdm-1mass-s8-fs8.npz": "007956e51f7c1ad5e0ccc417ed6244bb8fdd0f92325c7fd6aa23a5bc098be53d",
    "lcdm-1mass-linear.npz": "07f69ba38526adc81717b77c6a5cf0bcb42e843abf5047bb79ee537f3a0c8686",
    "lcdm-1mass-cb-linear.npz": "7bef62326b01058ca2df8c24b519e480161ca5ce50c5bf00bdcf6dea7bf83911",
}


def directory():
    """Where the networks live: cloelib's own directory when it holds them or can
    be written, else ``sp_validation-cloe-networks`` in the temporary directory."""
    import os
    import tempfile

    import cloelib.cosmology.cosmopower_jax_cosmology as cp

    own = Path(cp.__file__).parent / "emulator-data-jax"
    if all((own / name).exists() for name in SHA256) or os.access(own.parent, os.W_OK):
        return own
    return Path(tempfile.gettempdir()) / "sp_validation-cloe-networks"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch():
    """Every network of :data:`SHA256` in :func:`directory`, checked; returns it."""
    out = directory()
    out.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        path = out / name
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{URL}/{name}", tmp)
            tmp.replace(path)
        if sha256(path) != digest:
            raise RuntimeError(f"{path} does not match its pinned sha256 {digest}")
    return out


def use_pinned():
    """Fetch the networks (:func:`fetch`) and have cloelib read each of them from
    there; files outside :data:`SHA256` go through cloelib as before."""
    import cloelib.cosmology.cosmopower_jax_cosmology as cp

    if getattr(cp.emulator_data, "pinned", False):
        return
    out, cloelib_data = fetch(), cp.emulator_data

    def emulator_data(filename, base_url=None):
        if filename in SHA256:
            return str(out / filename)
        return cloelib_data(filename, base_url)

    emulator_data.pinned = True
    cp.emulator_data = emulator_data


if __name__ == "__main__":
    print(fetch())
