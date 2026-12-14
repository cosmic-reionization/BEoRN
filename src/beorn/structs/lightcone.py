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
