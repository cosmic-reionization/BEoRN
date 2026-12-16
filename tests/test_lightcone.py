"""Tests for Lightcone.oblique_slice (tilted 2D lightcone slice) on small synthetic periodic cubes.

Tolerances: the output is float32, so "exact" comparisons allow float32 rounding (FLOAT_TOL,
relative to fields of order one). Comparisons against an analytic field additionally allow the
known error of linear interpolation, which is much larger and is bounded explicitly.
"""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from beorn.structs import Lightcone
from beorn.structs.parameters import Parameters

N_CELL = 16
SNAPSHOT_Z = np.array([6.0, 7.0, 8.5, 10.0])
FLOAT_TOL = 5e-6          # float32 rounding for fields of order one
TILTED = (3, 0, 4)        # norm 5: unit vector (0.6, 0, 0.8), exact repeat after 5 * N_CELL steps


def make_cube(field_4d, snapshot_z=SNAPSHOT_Z):
    """Minimal stand-in for a TemporalCube: only ``.z`` and the field attribute are used."""
    return SimpleNamespace(z=np.asarray(snapshot_z, dtype=float), field=np.asarray(field_4d, dtype=float))


def make_lightcone(redshifts):
    """Lightcone holding only the line-of-sight redshifts (oblique_slice does not use .data)."""
    return Lightcone(data=None, redshifts=np.asarray(redshifts, dtype=float), parameters=None, quantity="field")


def path(n_los, direction, slice_number):
    """Unwrapped sightline positions (x, z) in cells, as defined in the docstring of oblique_slice."""
    unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    steps = np.arange(n_los)
    return slice_number + steps * unit[0], steps * unit[2]


def reference_slice(cube, redshifts, direction, slice_number):
    """Independent reference: scipy periodic linear interpolation + np.interp in redshift.

    mode="grid-wrap" has period N (the correct periodic box); mode="wrap" has period N - 1.
    """
    x, z = path(len(redshifts), direction, slice_number)
    y = np.arange(N_CELL)
    coords = np.array([np.broadcast_to(x, (N_CELL, x.size)),
                       np.broadcast_to(y[:, None], (N_CELL, x.size)),
                       np.broadcast_to(z, (N_CELL, x.size))])
    per_snapshot = np.array([map_coordinates(np.nan_to_num(snap), coords, order=1, mode="grid-wrap")
                             for snap in cube.field])           # (n_snap, N_CELL, n_los)
    order = np.argsort(cube.z)
    out = np.empty((N_CELL, len(redshifts)))
    for i, z_los in enumerate(redshifts):
        for j in range(N_CELL):
            out[j, i] = np.interp(z_los, cube.z[order], per_snapshot[order, j, i])
    return out


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def los_redshifts():
    # 200 steps: the tilted path wraps around the 16-cell box many times in x and z
    return np.linspace(SNAPSHOT_Z.min(), 9.9, 200)


# ── fields with a known answer ────────────────────────────────────────────────

def test_constant_field(los_redshifts):
    cube = make_cube(np.full((4, N_CELL, N_CELL, N_CELL), 3.25))
    out = make_lightcone(los_redshifts).oblique_slice(cube, slice_number=5, direction=TILTED)
    assert out.shape == (N_CELL, los_redshifts.size) and out.dtype == np.float32
    assert np.abs(out - 3.25).max() <= 3.25 * FLOAT_TOL


def test_field_varying_only_with_redshift(los_redshifts):
    values = np.array([1.0, -2.0, 0.5, 4.0])                      # one value per snapshot
    cube = make_cube(values[:, None, None, None] * np.ones((4, N_CELL, N_CELL, N_CELL)))
    out = make_lightcone(los_redshifts).oblique_slice(cube, direction=TILTED)
    expected = np.interp(los_redshifts, SNAPSHOT_Z, values)
    assert np.abs(out - expected[None, :]).max() <= 4.0 * FLOAT_TOL


def test_field_varying_only_with_y_is_unchanged(los_redshifts):
    profile = np.sin(2 * np.pi * np.arange(N_CELL) / N_CELL) + 0.1 * np.arange(N_CELL)
    cube = make_cube(np.broadcast_to(profile[None, None, :, None], (4, N_CELL, N_CELL, N_CELL)))
    out = make_lightcone(los_redshifts).oblique_slice(cube, direction=TILTED)
    assert np.abs(out - profile[:, None]).max() <= 2.0 * FLOAT_TOL


def test_sinusoid_within_linear_interpolation_error(los_redshifts):
    mode_x, mode_z = 1, 2                                         # periods per box
    kx, kz = 2 * np.pi * mode_x / N_CELL, 2 * np.pi * mode_z / N_CELL
    ix, iy, iz = np.meshgrid(*(np.arange(N_CELL),) * 3, indexing="ij")
    cube = make_cube(np.broadcast_to(np.sin(kx * ix + kz * iz), (4, N_CELL, N_CELL, N_CELL)))
    out = make_lightcone(los_redshifts).oblique_slice(cube, slice_number=3, direction=TILTED)

    x, z = path(los_redshifts.size, TILTED, 3)
    exact = np.sin(kx * x + kz * z)
    error = np.abs(out - exact[None, :]).max()
    # linear interpolation of a unit sinusoid is wrong by at most 1 - cos(k/2) per axis
    bound = (1 - np.cos(kx / 2)) + (1 - np.cos(kz / 2))
    assert error <= bound + FLOAT_TOL
    assert error > 100 * FLOAT_TOL            # the error is interpolation error, not rounding


# ── independent numerical reference ───────────────────────────────────────────

@pytest.mark.parametrize("direction, slice_number", [(TILTED, 0), (TILTED, 7), ((12, 0, 29), 15), ((-1, 0, 3), 2)])
def test_random_space_time_field_matches_scipy(rng, los_redshifts, direction, slice_number):
    cube = make_cube(rng.normal(size=(4, N_CELL, N_CELL, N_CELL)))
    out = make_lightcone(los_redshifts).oblique_slice(cube, slice_number=slice_number, direction=direction)
    expected = reference_slice(cube, los_redshifts, direction, slice_number)
    assert np.abs(out - expected).max() <= 10 * FLOAT_TOL


def test_blob_across_periodic_boundary_matches_scipy(los_redshifts):
    # Gaussian blob centred on the box corner, so it is split across all periodic boundaries
    offset = np.minimum(np.arange(N_CELL), N_CELL - np.arange(N_CELL))        # periodic distance to 0
    r2 = offset[:, None, None] ** 2 + offset[None, :, None] ** 2 + offset[None, None, :] ** 2
    cube = make_cube(np.broadcast_to(np.exp(-r2 / (2 * 2.0 ** 2)), (4, N_CELL, N_CELL, N_CELL)))
    direction, slice_number = (1, 0, 1), 0     # the diagonal passes through the corner again after wrapping
    out = make_lightcone(los_redshifts).oblique_slice(cube, slice_number=slice_number, direction=direction)
    expected = reference_slice(cube, los_redshifts, direction, slice_number)
    assert np.abs(out - expected).max() <= 10 * FLOAT_TOL
    # the blob is seen at the start and again each time the wrapped sightline returns to the corner
    x, _ = path(los_redshifts.size, direction, slice_number)
    back_at_corner = np.argmin(np.abs(x - N_CELL))
    assert out[0, 0] == pytest.approx(1.0) and out[0, back_at_corner] > 0.9
    # no jump at the periodic boundary: neighbouring samples of this smooth field stay close
    assert np.abs(np.diff(out, axis=1)).max() < 0.35


# ── snapshot handling ─────────────────────────────────────────────────────────

def test_exact_snapshot_redshifts_and_endpoints(rng):
    cube = make_cube(rng.normal(size=(4, N_CELL, N_CELL, N_CELL)))
    out = make_lightcone(SNAPSHOT_Z).oblique_slice(cube, slice_number=4, direction=(0, 0, 1))
    for i in range(SNAPSHOT_Z.size):          # step i along z at x = 4, taken purely from snapshot i
        assert np.abs(out[:, i] - cube.field[i, 4, :, i]).max() <= 10 * FLOAT_TOL


def test_reversed_snapshot_order_gives_identical_result(rng, los_redshifts):
    field = rng.normal(size=(4, N_CELL, N_CELL, N_CELL))
    lightcone = make_lightcone(los_redshifts)
    ascending = lightcone.oblique_slice(make_cube(field), direction=TILTED)
    descending = lightcone.oblique_slice(make_cube(field[::-1], SNAPSHOT_Z[::-1]), direction=TILTED)
    assert np.array_equal(ascending, descending)


@pytest.mark.parametrize("bad_z", [5.9, 10.1])
def test_no_extrapolation_outside_snapshot_range(rng, bad_z):
    cube = make_cube(rng.normal(size=(4, N_CELL, N_CELL, N_CELL)))
    with pytest.raises(ValueError, match="outside the snapshot range"):
        make_lightcone([7.0, bad_z]).oblique_slice(cube)


# ── input validation and immutability ─────────────────────────────────────────

@pytest.mark.parametrize("direction", [(0, 0, 0), (1, 1, 1), (1, 0, 0), (1, 0, -2), (1, 2), (np.nan, 0, 1)])
def test_invalid_directions_are_rejected(rng, direction):
    cube = make_cube(rng.normal(size=(4, N_CELL, N_CELL, N_CELL)))
    with pytest.raises(ValueError, match="direction"):
        make_lightcone([7.0]).oblique_slice(cube, direction=direction)


def test_rsd_quantity_is_rejected():
    lightcone = Lightcone(data=None, redshifts=np.array([7.0]), parameters=None, quantity="Grid_dTb_RSD")
    with pytest.raises(ValueError, match="RSD"):
        lightcone.oblique_slice(SimpleNamespace())


def test_input_is_not_modified_and_nans_become_zero(rng, los_redshifts):
    field = rng.normal(size=(4, N_CELL, N_CELL, N_CELL))
    field[:, 3, 5, :] = np.nan
    cube = make_cube(field)
    before = cube.field.copy()
    out = make_lightcone(los_redshifts).oblique_slice(cube, slice_number=3, direction=(0, 0, 1))
    assert np.array_equal(cube.field, before, equal_nan=True)
    assert np.all(np.isfinite(out)) and np.all(out[5, :] == 0)


# ── geometry ──────────────────────────────────────────────────────────────────

def test_exact_repetition_distance(rng):
    # direction (3, 0, 4) has norm 5, so after 5 * N_CELL unit steps the sightline has moved by
    # (3, 0, 4) whole boxes and must sample the same cells again -- and not earlier.
    repeat = 5 * N_CELL
    cube = make_cube(np.broadcast_to(rng.normal(size=(N_CELL, N_CELL, N_CELL)), (4, N_CELL, N_CELL, N_CELL)))
    out = make_lightcone(np.full(2 * repeat, 7.0)).oblique_slice(cube, slice_number=2, direction=TILTED)
    assert np.abs(out[:, :repeat] - out[:, repeat:]).max() <= 10 * FLOAT_TOL
    for lag in range(1, repeat):
        assert np.abs(out[:, :repeat] - out[:, lag:lag + repeat]).max() > 0.1


def test_zero_tilt_reproduces_axial_lightcone(rng):
    """direction = (0, 0, 1) must give exactly the slice of the tools21cm lightcone from build()."""
    parameters = Parameters()
    parameters.simulation.Lbox = 100
    parameters.simulation.Ncell = N_CELL
    field = rng.normal(size=(4, N_CELL, N_CELL, N_CELL))
    field[1, 2, 3, 4] = np.nan
    cube = SimpleNamespace(z=SNAPSHOT_Z, Grid_dTb=field)
    lightcone = Lightcone.build(parameters, cube, quantity="Grid_dTb")
    assert lightcone.redshifts.size > 3 * N_CELL        # several box crossings
    for slice_number in (0, N_CELL // 2, N_CELL - 1):
        zero_tilt = lightcone.oblique_slice(cube, slice_number=slice_number, direction=(0, 0, 1))
        assert np.array_equal(zero_tilt, lightcone.data[slice_number])
