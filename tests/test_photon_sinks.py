"""Photon sinks in the bubble-growth ODE: maximum bubble radius R_max / mean free path (issue #61)."""
import sys
import types

# Optional dependency stub: importing beorn may pull in the pylians backend.
if "MAS_library" not in sys.modules:
    sys.modules["MAS_library"] = types.SimpleNamespace(MASL=None)

import numpy as np
import pytest

from beorn.astro import mfp_length, mfp_cut
from beorn.structs.parameters import Parameters
from beorn.precomputation.solver import RadiationProfileSolver
from beorn.precomputation.massaccretion import mass_accretion


# Tight ODE tolerances for comparisons between solutions: at BEoRN's defaults (rtol = atol = 1e-2, atol on the
# volume) small radii scatter by ~0.02 cMpc/h between integrations.
TIGHT = dict(ode_rtol=1e-8, ode_atol=1e-12)


def _params(**solver_overrides):
    params = Parameters()
    params.solver.halo_mass_nbin = 8
    params.solver.halo_mass_accretion_alpha = np.array([0.7, 0.9])
    params.solver.redshifts = np.arange(20, 5.9, -0.25)
    params.solver.ode_rtol, params.solver.ode_atol = TIGHT['ode_rtol'], TIGHT['ode_atol']
    for key, value in solver_overrides.items():
        setattr(params.solver, key, value)
    return params


def _bubble_radius(**solver_overrides):
    """R_bubble (cMpc/h) of a small mass x accretion-rate grid, shape (mass, alpha, z), z from 20 to 6."""
    params = _params(**solver_overrides)
    solver = RadiationProfileSolver(params, params.solver.redshifts)
    solver.z_bins = params.solver.redshifts
    solver.halo_mass_evolution, solver.halo_mass_derivative = mass_accretion(
        params, solver.z_bins, params.solver.halo_mass_bin_centers,
        params.solver.halo_mass_accretion_alpha_bin_centers)
    return solver.R_bubble()


@pytest.fixture(scope='module')
def radius_no_sinks():
    return _bubble_radius()


def test_mfp_length():
    assert mfp_length(_params(), 7.0) == np.inf
    assert mfp_length(_params(mfp_model='Constant', R_max=5.0), 7.0) == 5.0
    assert mfp_length(_params(mfp_model=lambda z: z / 2), 7.0) == 3.5
    with pytest.raises(ValueError, match='R_max'):
        mfp_length(_params(mfp_model='constant'), 7.0)
    with pytest.raises(ValueError, match='Unknown mfp_model'):
        mfp_length(_params(mfp_model='nonexistent'), 7.0)
    with pytest.raises(ValueError, match='Unknown mfp_cut'):
        mfp_cut(_params(mfp_cut='step'))


def test_profile_hash_unchanged_by_default_and_changes_with_sinks():
    base = _params()
    assert base.profiles_hash() == _params(mfp_model='NONE', R_max=3.0, mfp_cut='exp').profiles_hash()
    assert base.beorn_hash() == _params(mfp_model='none', R_max=3.0).beorn_hash()
    hard = _params(mfp_model='constant', R_max=3.0)
    assert base.profiles_hash() != hard.profiles_hash()
    assert base.profiles_fstar_hash() != hard.profiles_fstar_hash()
    assert hard.profiles_hash() != _params(mfp_model='constant', R_max=5.0).profiles_hash()
    assert hard.profiles_hash() != _params(mfp_model='constant', R_max=3.0, mfp_cut='exp').profiles_hash()
    assert base.beorn_hash() != hard.beorn_hash()


def test_no_sinks_is_unchanged(radius_no_sinks):
    # a cap far beyond any bubble leaves the integration unchanged
    np.testing.assert_array_equal(_bubble_radius(mfp_model='constant', R_max=1e6), radius_no_sinks)


def test_hard_cut_saturates_at_R_max(radius_no_sinks):
    R_max = 3.0
    assert radius_no_sinks[-1, 0, -1] > 2 * R_max   # the cap matters for the largest haloes
    radius = _bubble_radius(mfp_model='constant', R_max=R_max)
    assert radius.max() <= R_max * (1 + 1e-12)
    # bubbles that would grow beyond R_max stop there, smaller ones are unchanged
    big = radius_no_sinks[..., -1] > 1.05 * R_max
    np.testing.assert_allclose(radius[..., -1][big], R_max, rtol=1e-3)
    small = radius_no_sinks.max(axis=-1) < 0.9 * R_max
    np.testing.assert_allclose(radius[small], radius_no_sinks[small], rtol=1e-6, atol=1e-6)


def test_hard_cut_with_default_tolerances():
    # the integrator steps past R_max at BEoRN's default tolerances, and the cap after the integration holds
    radius = _bubble_radius(mfp_model='constant', R_max=3.0, ode_rtol=1e-2, ode_atol=1e-2)
    assert radius.max() <= 3.0 * (1 + 1e-12)
    np.testing.assert_allclose(radius[-1, 0, -1], 3.0)


def test_exp_cut_attenuates(radius_no_sinks):
    radius = _bubble_radius(mfp_model='constant', R_max=3.0, mfp_cut='exp')
    assert np.all(radius <= radius_no_sinks + 1e-3)
    assert radius[-1, 0, -1] < 0.8 * radius_no_sinks[-1, 0, -1]
    # a longer mean free path attenuates less
    assert np.all(_bubble_radius(mfp_model='constant', R_max=10.0, mfp_cut='exp')[..., -1] >= radius[..., -1] - 1e-3)


def test_callable_length_matches_constant():
    np.testing.assert_array_equal(_bubble_radius(mfp_model=lambda z: 3.0),
                                  _bubble_radius(mfp_model='constant', R_max=3.0))


def test_hard_cut_with_decreasing_length_keeps_grown_bubbles():
    # L falls from 6 to 2 cMpc/h: a bubble is capped at the largest L reached so far, not at the current L
    def length(z):
        return np.interp(z, [6.0, 20.0], [2.0, 6.0])
    z = _params().solver.redshifts
    radius = _bubble_radius(mfp_model=length)
    assert np.all(radius <= np.maximum.accumulate(length(z)) * (1 + 1e-12))
    assert radius[-1, 0, -1] > length(z[-1])


# ── Overlap spreading (painting/spread.py) ──────────────────────────────────────────────────────

from scipy.ndimage import distance_transform_edt
from beorn.painting.spread import spreading_excess_fast


def _overlap_grid(excess_per_cell, n=32):
    """Neutral n^3 grid with a 4^3 ionized block in the centre carrying excess_per_cell above 1 per cell.
    Returns the grid and the distance (in cells) of every cell from the block."""
    grid = np.zeros((n, n, n))
    block = (slice(n // 2 - 2, n // 2 + 2),) * 3
    grid[block] = 1.0 + excess_per_cell
    outside = np.ones_like(grid)
    outside[block] = 0
    return grid, distance_transform_edt(outside)


def test_spreading_without_sinks_conserves_photons():
    grid, _ = _overlap_grid(3.0)
    out = spreading_excess_fast(_params(), grid)
    assert out.max() <= 1 + 1e-12
    np.testing.assert_allclose(out.sum(), grid.sum())
    # a length larger than the distance the excess travels changes nothing
    np.testing.assert_array_equal(
        spreading_excess_fast(_params(mfp_model='constant', R_max=1.0), grid, sink_length=20.0), out)


def test_spreading_hard_cut_stays_within_length():
    grid, dist = _overlap_grid(20.0)
    free = spreading_excess_fast(_params(), grid)
    assert np.any(free[dist > 2.0] > 0)           # without sinks, the excess travels beyond 2 cells
    out = spreading_excess_fast(_params(mfp_model='constant', R_max=1.0), grid, sink_length=2.0)
    assert out.max() <= 1 + 1e-12
    assert np.all(out[dist > 2.0] == 0)            # ... and with them it does not
    np.testing.assert_allclose(out[(dist > 0) & (dist <= 2.0)], 1.0)   # cells within L are ionized
    assert out.sum() < grid.sum()                  # the rest of the excess is lost


def test_spreading_hard_cut_conserves_when_excess_fits():
    grid, dist = _overlap_grid(1.0)                # excess 64 cells, fits within 2 cells of the block
    out = spreading_excess_fast(_params(mfp_model='constant', R_max=1.0), grid, sink_length=2.0)
    np.testing.assert_allclose(out.sum(), grid.sum())
    assert np.all(out[dist > 2.0] == 0)


def test_spreading_exp_cut_attenuates():
    grid, dist = _overlap_grid(5.0)
    free = spreading_excess_fast(_params(), grid)
    params = _params(mfp_model='constant', R_max=1.0, mfp_cut='exp')
    short = spreading_excess_fast(params, grid, sink_length=1.0)
    long_ = spreading_excess_fast(params, grid, sink_length=50.0)
    assert short.max() <= 1 + 1e-12
    assert short.sum() < long_.sum() < free.sum()
    assert long_.sum() > 0.9 * free.sum()
    # attenuation does not move the excess farther than without sinks
    assert dist[short > 0].max() <= dist[free > 0].max()


def test_spreading_with_sinks_does_not_fill_box():
    # without sinks an excess larger than the box volume ionizes every cell; with sinks it cannot
    grid, dist = _overlap_grid(1000.0)
    assert grid.sum() > grid.size
    np.testing.assert_array_equal(spreading_excess_fast(_params(), grid), 1.0)
    out = spreading_excess_fast(_params(mfp_model='constant', R_max=1.0), grid, sink_length=3.0)
    assert np.all(out[dist > 3.0] == 0)


def test_coordinator_passes_length_in_cells(monkeypatch):
    from types import SimpleNamespace
    from beorn.painting.coordinator import PaintingCoordinator
    calls = []
    monkeypatch.setattr("beorn.painting.coordinator.spreading_excess_fast",
                        lambda parameters, grid, **kwargs: calls.append(kwargs) or grid)
    params = _params()
    params.simulation.Lbox, params.simulation.Ncell = 100.0, 50     # 2 cMpc/h cells
    coordinator = SimpleNamespace(parameters=params)
    PaintingCoordinator._spread_excess(coordinator, None, 7.0)
    params.solver.mfp_model, params.solver.R_max = 'constant', 10.0
    PaintingCoordinator._spread_excess(coordinator, None, 7.0)
    params.solver.mfp_model = lambda z: z
    PaintingCoordinator._spread_excess(coordinator, None, 7.0)
    assert calls == [{}, {'sink_length': 5.0}, {'sink_length': 3.5}]
