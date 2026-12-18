"""Redshift-dependent clumping factor C(z) and residual neutral fraction (issue #60)."""
import sys
import types

# Optional dependency stub: importing beorn may pull in the pylians backend.
if "MAS_library" not in sys.modules:
    sys.modules["MAS_library"] = types.SimpleNamespace(MASL=None)

import numpy as np
import pytest

from beorn.astro import CLUMPING_MODELS, clumping_factor
from beorn.structs.parameters import Parameters
from beorn.structs.derived_quantities import GridDerivedPropertiesMixin


def _params(**solver_overrides):
    params = Parameters()
    for key, value in solver_overrides.items():
        setattr(params.solver, key, value)
    return params


def test_constant_model_uses_clumping():
    assert clumping_factor(_params(clumping=3.0), 8.0) == 3.0
    assert clumping_factor(_params(clumping=3.0, clumping_model='Constant'), 8.0) == 3.0


@pytest.mark.parametrize("name, z, expected", [
    ('mellema2006', 6.0, 27.466 * np.exp(-0.114 * 6 + 0.001328 * 36)),
    ('pawlik2009', 6.0, 1 + np.exp(3.76) * 6 ** -1.71),
    ('shull2012', 5.0, 2.9),
    ('mao2020', 10.0, 158 * np.exp(-3.34 + 0.576)),
])
def test_published_fits(name, z, expected):
    np.testing.assert_allclose(clumping_factor(_params(clumping_model=name), z), expected)
    # names are case-insensitive
    np.testing.assert_allclose(clumping_factor(_params(clumping_model=name.capitalize()), z), expected)


def test_fits_grow_towards_low_redshift():
    z = np.array([15.0, 10.0, 6.0])
    for name, fit in CLUMPING_MODELS.items():
        assert np.all(np.diff(fit(z)) > 0), name


def test_callable_model():
    assert clumping_factor(_params(clumping_model=lambda z: 2 + z), 8.0) == 10.0


def test_unknown_model_raises():
    with pytest.raises(ValueError, match='Unknown clumping_model'):
        clumping_factor(_params(clumping_model='nonexistent'), 8.0)


def test_profile_hash_default_matches_constant_and_changes_with_model():
    base = _params()
    assert base.profiles_hash() == _params(clumping_model='CONSTANT').profiles_hash()
    assert base.profiles_hash() != _params(clumping_model='pawlik2009').profiles_hash()
    assert _params(clumping_model='Pawlik2009').profiles_hash() == _params(clumping_model='pawlik2009').profiles_hash()
    assert _params(clumping_model='pawlik2009').profiles_hash() != _params(clumping_model='mellema2006').profiles_hash()
    assert base.profiles_fstar_hash() != _params(clumping_model='mao2020').profiles_fstar_hash()


def _fit_a(z):
    return 2.0


def _fit_b(z):
    return 3.0


def test_profile_hash_distinguishes_callables():
    assert _params(clumping_model=_fit_a).profiles_hash() != _params(clumping_model=_fit_b).profiles_hash()


def test_default_new_fields_leave_other_hashes_unchanged():
    base = _params()
    assert base.beorn_hash() == _params(clumping_model='constant').beorn_hash()
    assert base.beorn_hash() != _params(clumping_model='pawlik2009').beorn_hash()
    residual = _params()
    residual.simulation.x_HI_residual = 1e-4
    assert base.beorn_hash() != residual.beorn_hash()
    assert base.unique_hash() != residual.unique_hash()


class _Grid(GridDerivedPropertiesMixin):
    def __init__(self, parameters, z):
        self.parameters = parameters
        self.z = z


def test_dTb_residual_neutral_fraction():
    params = Parameters()
    grid = _Grid(params, 7.0)
    delta_b = np.array([-0.5, 0.0, 1.0])
    x_HII = np.array([1.0, 1.0, 0.5])
    temp = np.full(3, 1e4)
    x_tot = np.full(3, 1e3)

    # default: a fully ionized cell has no signal
    dTb = grid._compute_dTb(temp, x_tot, delta_b, x_HII)
    assert dTb[0] == 0 and dTb[1] == 0 and dTb[2] > 0

    params.simulation.x_HI_residual = 1e-4
    dTb_res = grid._compute_dTb(temp, x_tot, delta_b, x_HII)
    # x_HI = (1 - x_HII) + x_HII x0 (1 + delta_b), and dTb is proportional to x_HI (1 + delta_b)
    x_HI = (1 - x_HII) + x_HII * 1e-4 * (1 + delta_b)
    np.testing.assert_allclose(dTb_res / (x_HI * (1 + delta_b)), dTb[2] / (0.5 * 2.0))
