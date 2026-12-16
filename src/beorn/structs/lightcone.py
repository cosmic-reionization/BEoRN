"""Wrapper class for building lightcones using tools21cm"""
import contextlib
import numpy as np
import tools21cm as t2c
from dataclasses import dataclass
from .parameters import Parameters
from .temporal_cube import TemporalCube


@contextlib.contextmanager
def _t2c_cosmology(parameters: Parameters):
    """Temporarily set the tools21cm cosmology (module globals in ``t2c.const``) to ours.

    tools21cm computes H(z) and comoving distances from ``t2c.const`` (default Om=0.27,
    h=0.7), not from anything passed to ``make_lightcone``. The previous values are
    restored on exit so other tools21cm calls are not affected.
    """
    const = t2c.const
    names = ("h", "H0", "Omega0", "lam", "q0", "OmegaB", "OmegaL")
    saved = {name: getattr(const, name) for name in names}
    cosmo = parameters.cosmology
    try:
        const.set_hubble_h(float(cosmo.h0))
        const.set_omega_matter(float(cosmo.Om))  # also sets lam = 1 - Om and q0
        const.set_omega_lambda(float(cosmo.Ol))
        const.set_omega_baryon(float(cosmo.Ob))
        const.OmegaL = float(cosmo.Ol)  # set_omega_lambda does not update OmegaL
        const.q0 = 0.5 * const.Omega0 - const.lam
        yield
    finally:
        for name, value in saved.items():
            setattr(const, name, value)


@dataclass
class Lightcone:
    """Class to handle lightcone data generated from a series of simulation snapshots."""

    data: np.ndarray
    """The lightcone data array, shape (Ncell, Ncell, n_z); the last axis is the line of sight."""

    redshifts: np.ndarray
    """Redshift of each line-of-sight slice (slices are one cell apart in comoving distance)."""

    parameters: Parameters
    """The parameters of the simulation."""

    quantity: str
    """The quantity represented in the lightcone (e.g., 'Grid_dTb' for brightness temperature)."""


    @classmethod
    def build(cls, parameters: Parameters, grid: TemporalCube, quantity='Grid_dTb') -> "Lightcone":
        # prepare the data to a format readable by tools21cm
        try:
            grid_data = getattr(grid, quantity)
        except AttributeError:
            raise ValueError(f"Quantity '{quantity}' not found in grid data.")

        def reading_function(i):
            # copy, so that the grid (or its lazy-load cache) is not modified in place
            return np.nan_to_num(np.asarray(grid_data[i, ...]), nan=0.0)

        redshifts = np.asarray(grid.z[:], dtype=float)
        # tools21cm expects the box length in comoving Mpc; BEoRN's Lbox is in Mpc/h
        box_length_mpc = parameters.simulation.Lbox / parameters.cosmology.h0

        with _t2c_cosmology(parameters):
            lightcone_data, lightcone_redshifts = t2c.make_lightcone(
                filenames = range(redshifts.size),
                file_redshifts = redshifts,
                reading_function = reading_function,
                los_axis = 2,
                raw_density = False,
                box_length_mpc = box_length_mpc,
            )

        return Lightcone(
            parameters = parameters,
            data = lightcone_data,
            redshifts = np.asarray(lightcone_redshifts),
            quantity = quantity,
        )

    def oblique_slice(self, grid: TemporalCube, slice_number: int = None, direction: tuple = (12, 0, 29)) -> np.ndarray:
        """2D lightcone slice along a sightline tilted in the x-z plane (for visualisation).

        The axial lightcone walks through the periodic box along the spatial z axis, so the same
        structures come back every box length. Here the sightline is tilted by atan(nx/nz) in the
        x-z plane, so it only returns to its starting point after Lbox * sqrt(nx^2 + nz^2) (for
        coprime integers nx, nz). The slice is sampled directly from the coeval cubes; it is not
        a transformation of the axial lightcone.

        Slice ``i`` is one cell of comoving path length further than slice ``i - 1``, exactly as
        in the axial lightcone, so ``self.redshifts`` applies unchanged. ``direction = (0, 0, 1)``
        reproduces ``self.data[slice_number]``.

        Args:
            grid: the same TemporalCube that was passed to :meth:`build`.
            slice_number: starting x position x0 in cells (default Ncell // 2). The sightline
                starts at (x0, y, 0).
            direction: line-of-sight direction (nx, ny, nz) in box coordinates; normalised here.
                ny must be 0 (y stays the transverse axis) and nz must be positive.

        Returns:
            Array of shape (Ncell, n_los), float32, same units as ``self.data``: first axis is y
            (in cells), second axis is the line of sight (``self.redshifts``).

        Interpolation: bilinear between the four neighbouring cells in the x-z plane (periodic),
        then linear in redshift between the two bracketing snapshots (the tools21cm convention).
        Bilinear interpolation smooths cell-scale structure wherever the sightline passes between
        cell centres. Redshift-space distortions are not supported (BEoRN's RSD field is built
        for a fixed Cartesian axis).
        """
        if "RSD" in self.quantity:
            raise ValueError(f"oblique_slice does not support '{self.quantity}': the RSD field is "
                             "computed for an axial line of sight and would be wrong on a tilted one.")

        direction = np.asarray(direction, dtype=float)
        if direction.shape != (3,) or not np.all(np.isfinite(direction)):
            raise ValueError(f"direction must be three finite numbers (nx, ny, nz), got {direction}.")
        if direction[1] != 0:
            raise ValueError("direction must have ny = 0: the sightline is tilted in the x-z plane only.")
        if direction[2] <= 0:
            raise ValueError("direction must have nz > 0: the sightline has to advance along the z axis.")
        nx, _, nz = direction / np.linalg.norm(direction)  # unit vector: one step = one cell of path

        grid_data = getattr(grid, self.quantity)
        snapshot_redshifts = np.asarray(grid.z[:], dtype=float)
        n_cell = grid_data.shape[1]
        if slice_number is None:
            slice_number = n_cell // 2

        def sample_snapshot(snapshot_index: int, x: float, z: float) -> np.ndarray:
            """Bilinear interpolation of one snapshot at (x, all y, z); x and z in cells."""
            snapshot = grid_data[snapshot_index]
            # lower neighbour and the fractional distance to it; the upper neighbour wraps
            # around because the simulation box is periodic
            ix0, iz0 = int(np.floor(x)) % n_cell, int(np.floor(z)) % n_cell
            ix1, iz1 = (ix0 + 1) % n_cell, (iz0 + 1) % n_cell
            fx, fz = x - np.floor(x), z - np.floor(z)
            # NaN -> 0 as in build(); nan_to_num copies, so the cube is never modified
            columns = [np.nan_to_num(np.asarray(snapshot[ix, :, iz], dtype=float), nan=0.0)
                       for ix, iz in ((ix0, iz0), (ix1, iz0), (ix0, iz1), (ix1, iz1))]
            return ((1 - fx) * (1 - fz) * columns[0] + fx * (1 - fz) * columns[1]
                    + (1 - fx) * fz * columns[2] + fx * fz * columns[3])

        oblique = np.zeros((n_cell, self.redshifts.size), dtype="float32")
        for i_los, z_los in enumerate(self.redshifts):
            if z_los < snapshot_redshifts.min() or z_los > snapshot_redshifts.max():
                raise ValueError(f"Lightcone redshift {z_los} is outside the snapshot range; no extrapolation.")

            # position after i_los steps of one cell along the sightline, wrapped into the box
            # (computed from i_los directly, so rounding errors do not accumulate)
            x = (slice_number + i_los * nx) % n_cell
            z = (i_los * nz) % n_cell

            # bracketing snapshots, found by value so the snapshot ordering does not matter
            z_low = snapshot_redshifts[snapshot_redshifts <= z_los].max()
            index_low = int(np.argmin(np.abs(snapshot_redshifts - z_low)))
            values_low = sample_snapshot(index_low, x, z)
            if z_low == snapshot_redshifts.max():
                # exactly at the highest snapshot: nothing above it to interpolate with
                oblique[:, i_los] = values_low
                continue
            z_high = snapshot_redshifts[snapshot_redshifts > z_los].min()
            index_high = int(np.argmin(np.abs(snapshot_redshifts - z_high)))
            values_high = sample_snapshot(index_high, x, z)

            # linear in redshift, written exactly as in tools21cm (_get_interp_slice)
            oblique[:, i_los] = ((z_los - z_low) * values_high + (z_high - z_los) * values_low) / (z_high - z_low)

        return oblique
