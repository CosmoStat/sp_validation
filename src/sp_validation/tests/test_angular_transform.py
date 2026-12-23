"""The transform from spectra to angles that the library takes when none is named."""

from types import SimpleNamespace

import numpy as np
import numpy.testing as npt
import pytest

from sp_validation import cloe, pipeline_3x2pt, sacc_io

LMAX = 300
INPUT = dict(
    logA=3.044,
    omch2=0.12,
    ombh2=0.022,
    h=0.67,
    n_s=0.96,
    m_nu=0.06,
    HMCode_logT_AGN=7.7,
)


def _operators(s, **transform):
    return cloe.DataVector.from_sacc(s, xi_lmax=LMAX, **transform).operators


def _prediction(s, **transform):
    return cloe.predict(INPUT, s, xi_lmax=LMAX, **transform)


@pytest.mark.parametrize("library", [_operators, _prediction])
def test_the_library_transforms_as_the_chain_does(library):
    """A chain averages the full sky over each angular bin. A vector or a prediction
    made without naming a transform is compared with it, so it must do the same: the
    full or the flat sky at one angle per bin is another model."""
    z = np.arange(0.005, 2.0, 0.01)
    theta = np.geomspace(10.0, 100.0, 5)
    s = sacc_io.new_sacc([(z, np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2))])
    zero = np.zeros(5)
    sacc_io.add_xi(s, (0, 0), theta, zero, zero, grid="reporting", theta_nom=theta)
    s.add_covariance(np.eye(10))
    # The probe section of a chain on a survey whose recipe adds nothing to it.
    chain = pipeline_3x2pt._probe_config(SimpleNamespace(probe=dict), "real")
    default = library(s)
    npt.assert_array_equal(default, library(s, xi_operator=chain["xi_operator"]))
    for other in ("points", "hankel"):
        assert not np.allclose(default, library(s, xi_operator=other), 0.01, 0)
