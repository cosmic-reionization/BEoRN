"""Painted ionized bubbles: exact volume and no offset (PaintingCoordinator.paint_single_mass_bin)."""
import sys
import types

if "MAS_library" not in sys.modules:
    sys.modules["MAS_library"] = types.SimpleNamespace(MASL=None)

import numpy as np
import pytest

from beorn.painting.coordinator import PaintingCoordinator
from beorn.painting.helpers import ifft_field
from beorn.structs.parameters import Parameters


class _Halos:
    def __init__(self, grid):
        self._grid = grid

    def to_mesh(self):
        return self._grid


def _paint(R_bubble, N=32, LBox=32.0, z=8.0, cell=(10, 16, 21)):
    params = Parameters()
    params.simulation.Ncell, params.simulation.Lbox = N, LBox
    params.simulation.cores, params.simulation.fft_backend = 1, "numpy"
    coordinator = types.SimpleNamespace(parameters=params)
    grid = np.zeros((N, N, N)); grid[cell] = 1.0
    radial_grid = np.logspace(np.log10(1e-2), np.log10(600), 200)   # RadiationProfileSolver.r_grid
    fa_xHII, _, _ = PaintingCoordinator.paint_single_mass_bin(
        coordinator, _Halos(grid), z, radial_grid, None, (R_bubble, None, None), store_grids=("Grid_xHII",))
    return ifft_field(fa_xHII, (N, N, N)), LBox / N


@pytest.mark.parametrize("R", [0.3, 2.0, 3.7, 5.0, 8.0])
def test_painted_volume_equals_bubble_volume(R):
    # the trapezoid rule on the log radial grid was off by up to ~+-10% depending on R (#59)
    painted, dx = _paint(R)
    assert painted.sum() * dx**3 == pytest.approx(4 / 3 * np.pi * R**3, rel=1e-6)


def test_painted_bubble_is_centred_on_its_halo():
    cell = (10, 16, 21)
    painted, _ = _paint(5.0, cell=cell)
    idx = np.indices(painted.shape)
    centroid = [(idx[a] * painted).sum() / painted.sum() for a in range(3)]
    assert np.allclose(centroid, cell, atol=1e-6)


@pytest.mark.parametrize("R", [3.7, 5.0, 8.0])
def test_painted_bubble_is_a_sharp_fully_ionized_sphere(R):
    # interior cells must be (close to) fully ionized and nothing is painted beyond R + 1 cell:
    # interpolating the step on the log radial grid smeared its edge and left x_HII ~ 0.93 inside
    cell = (10, 16, 21)
    painted, dx = _paint(R, cell=cell)
    idx = np.indices(painted.shape)
    r = np.sqrt(sum((idx[a] - cell[a]) ** 2 for a in range(3))) * dx
    assert np.allclose(painted[r < R - dx], painted[cell], rtol=1e-6)       # flat interior
    # x_HII != 1 inside only through the mismatch between the number of cell centres with r < R and
    # 4/3 pi R^3 (lattice-point counting: ~2% at R = 8 cells, ~8% at R = 5 cells)
    assert abs(painted[cell] - 1) < 0.1
    assert np.all(np.abs(painted[r > R + dx]) < 1e-8)                       # sharp edge
