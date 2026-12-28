"""The CosmoPower-JAX networks the theory evaluates, fetched by checksum.

cloelib reads its networks from ``cloelib/cosmology/emulator-data-jax/`` and, when one
is missing, downloads it from the emulator repository's ``main``, which has moved:
the sigma8 network there no longer matches the bytes the CLOE chains were run and
validated with. :func:`fetch` puts the pinned bytes in :func:`directory`, from the
repository commits of :data:`PINS`, and refuses any file whose sha256 differs;
:func:`use_pinned`, which :mod:`.cosmology` and :mod:`.theory` call on import, makes cloelib read those
files from there, so a read-only cloelib (an lc environment) works too. Compute nodes
without internet read the copy among the named products, :data:`PRODUCT`.
The container build fetches them once into cloelib's own directory::

    python -m sp_validation.cloe.networks
"""

import functools
import hashlib
import os
import urllib.request
from pathlib import Path

from .. import data_roots

URL = (
    "https://raw.githubusercontent.com/cosmopower-organization/"
    "Euclid-DR1-matter-emulators/{commit}/emulators/{family}/hmcode/{name}"
)
#: file -> sha256, by the repository commit each is read from. HMcode-2020 + feedback
#: total and cold P(k), sigma8, and the linear total and cold P(k), for LCDM with one
#: massive neutrino (4 Oct 2026) and for LCDM with massless or three degenerate
#: neutrinos, wCDM and w0wa CDM (25 Nov 2026).
PINS = {
    "61144e21f807a59025b2e4f7aebf2e17f3c86e65": {
        "lcdm-1mass-nonlinear.npz": "25dfe45bc34ddd8b6d837b5728324f7f8cb9691438c9264c3aef1380c38ee5ac",
        "lcdm-1mass-cb-nonlinear.npz": "f9cc89da412e11b8952ff083ad86dacb7327dfa13591899b32cd607de60d1394",
        "lcdm-1mass-s8-fs8.npz": "007956e51f7c1ad5e0ccc417ed6244bb8fdd0f92325c7fd6aa23a5bc098be53d",
        "lcdm-1mass-linear.npz": "07f69ba38526adc81717b77c6a5cf0bcb42e843abf5047bb79ee537f3a0c8686",
        "lcdm-1mass-cb-linear.npz": "7bef62326b01058ca2df8c24b519e480161ca5ce50c5bf00bdcf6dea7bf83911",
    },
    "9518925fb96fbd7abbe87a6b60a66665e4ef0392": {
        "lcdm-0mass-cb-linear.npz": "a3454dd7012f83c0668c245109de6a68054913ed9a1c5eaeb373a5f233dac7f4",
        "lcdm-0mass-cb-nonlinear.npz": "1a0c9bf17515740998cfcfe54316a6715968e03f4a06bbfdc6ad2dc26f99ad07",
        "lcdm-0mass-linear.npz": "9cb69f83ea48c6bdd24a373df8ca067763fc13ae0504921337fa9aab1d10b516",
        "lcdm-0mass-nonlinear.npz": "b11d91eff290c60a416cb3f0e55f977a420bd2c4d85bae816b2ff917b4c99e3a",
        "lcdm-0mass-s8-fs8.npz": "2c2973e4bc26435762ffc935149dbd60357c8f05545911a6ddd1cbab42d794a1",
        "lcdm-3mass-cb-linear.npz": "954871c7cc4550e8e6b4ffc4f95faa6131c79613b2627b4b02c1337aebc5c82d",
        "lcdm-3mass-cb-nonlinear.npz": "b2ddd4840892b3943116b8d87235a015a72894338ef0071f42587597caca7f97",
        "lcdm-3mass-linear.npz": "d8bbc6e761d11b763de3f6262d95b4380011b7527da49705f15f0240c2d2f889",
        "lcdm-3mass-nonlinear.npz": "68ba6c8bfd732fb009b8cceb32a549f2dece3dd9b942921eba3f6ec979c974d4",
        "lcdm-3mass-s8-fs8.npz": "a1eb0a6fdef7e851776b3decf1ce90b79e6b3bcc666f69e4edd7343b84029847",
        "w0wa-1mass-cb-linear.npz": "8843f03c136498400201e06719540b180773b536e12c9c3a7b07d31278155209",
        "w0wa-1mass-cb-nonlinear.npz": "ff84eefab75f537f0ec7895e733ce3a373745be6c16234351f141c43d9fdef88",
        "w0wa-1mass-linear.npz": "fe4ed15a61abfa0856e8539394467f9b4f0d65c0998a3c90dff397de9bf9fa74",
        "w0wa-1mass-nonlinear.npz": "710ed5e692a5bd10bec49fb2184ef254d1907ca848e7adc395db3de0685aef07",
        "w0wa-1mass-s8-fs8.npz": "f726818182423267031c10eace65e2c81de45b26d43d795a9eda61b871419dce",
        "w0wa-3mass-cb-linear.npz": "3e68738bf4b09bfe1d8138f0df5999f6844a3c9164e623eaf42c7c8daf2196ec",
        "w0wa-3mass-cb-nonlinear.npz": "5fcc62cedf385674113fe682af475ca1fb0ca602998196dd6162213e8faad95b",
        "w0wa-3mass-linear.npz": "5bc2c9440bfaf493444bfc973dc7d2bbedecb686e880db6de512481d143d83be",
        "w0wa-3mass-nonlinear.npz": "8dd690f306fdfc52ee192e21dbebaaa2a83c8aae62caf16b1b61650a143722f5",
        "w0wa-3mass-s8-fs8.npz": "444328c1334707fe3082b33c8c937abb4876217d72c9b459dbc0620e913d016f",
        "wcdm-1mass-cb-linear.npz": "25a985d830de4fb03e82a8425ff30cebe011ba69815d8b469b503970576a89e5",
        "wcdm-1mass-cb-nonlinear.npz": "8696ef017549a92053e848e6e9903bbaff88c240c8eb89d40e991ead974a0d87",
        "wcdm-1mass-linear.npz": "de221f3678242869c857bbaf263c83d82ce92467c8a7bc0522c75227e568cd34",
        "wcdm-1mass-nonlinear.npz": "1941a896a2ba88ed9b21f1fd54b269a2681d48c7488d02eca789dbee48f9fba0",
        "wcdm-1mass-s8-fs8.npz": "8db6804a33ef2d6f1a6f3223056538bb0bf7cb01a48f06fb66413d8c49c2169a",
        "wcdm-3mass-cb-linear.npz": "f19c7a2e3adf98d2532dab5f6eeb611c6e9bd153913df367c326987156b2b85b",
        "wcdm-3mass-cb-nonlinear.npz": "448c76067060bc43b650025cc88bae63ee2919d93f8b03387bbe15351d817019",
        "wcdm-3mass-linear.npz": "a524890b92f173273ff7a64b995909b7ca9c8bdb879a06e63e0b0701e79d5452",
        "wcdm-3mass-nonlinear.npz": "0b9a3b2a488f9845ac4fd7ebf30010815f3fcccebdfbf589bfc8493219b906fa",
        "wcdm-3mass-s8-fs8.npz": "89a0bb0d6781f3036d44a9cbf868f1e734df86dc5ff7e8d734165804701d0954",
    },
}
#: The networks as a named product (config/data_roots.yaml), where the machine has it.
PRODUCT = "${unions_products}/cloe-networks/2026-11-25"
SHA256 = {name: digest for pins in PINS.values() for name, digest in pins.items()}


def directory(name):
    """Where network ``name`` lives: cloelib's own directory when it holds it, else
    :data:`PRODUCT` when this machine has it, else cloelib's own when it can be
    written, else ``sp_validation-cloe-networks`` in the temporary directory."""
    import tempfile

    import cloelib.cosmology.cosmopower_jax_cosmology as cp

    own = Path(cp.__file__).parent / "emulator-data-jax"
    if (own / name).exists():
        return own
    product = Path(data_roots.expand(PRODUCT))
    if (product / name).exists():
        return product
    if os.access(own.parent, os.W_OK):
        return own
    return Path(tempfile.gettempdir()) / "sp_validation-cloe-networks"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fetch(name):
    """The path of network ``name`` in :func:`directory`, downloaded if missing and
    checked against its pinned sha256."""
    path = directory(name) / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        commit = next(c for c, pins in PINS.items() if name in pins)
        tmp = path.with_suffix(f".{os.getpid()}.part")
        url = URL.format(commit=commit, family=name.split("-")[0], name=name)
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    if sha256(path) != SHA256[name]:
        raise RuntimeError(f"{path} does not match its pinned sha256 {SHA256[name]}")
    return path


def use_pinned():
    """Have cloelib read each network of :data:`SHA256` through :func:`fetch`; others
    go through cloelib as before."""
    import cloelib.cosmology.cosmopower_jax_cosmology as cp

    if getattr(cp.emulator_data, "pinned", False):
        return
    cloelib_data = cp.emulator_data

    @functools.lru_cache(maxsize=None)
    def emulator_data(filename, base_url=None):
        if filename in SHA256:
            return str(fetch(filename))
        return cloelib_data(filename, base_url)

    emulator_data.pinned = True
    cp.emulator_data = emulator_data


if __name__ == "__main__":
    for network in SHA256:
        print(fetch(network))
