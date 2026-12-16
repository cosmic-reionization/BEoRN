"""Painting coordinator: orchestrate conversion of 1D profiles into 3D maps."""
import os
import time
from datetime import timedelta
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.integrate import trapezoid as _trapz
from scipy.interpolate import interp1d
import h5py
from pathlib import Path
from tqdm.auto import tqdm
try:
    from mpi4py import MPI
    from mpi4py.futures import MPICommExecutor
    MPI_ENABLED = True
except (ImportError, RuntimeError):
    MPI_ENABLED = False

from .helpers import (
    TQDM_KWARGS,
    _GPU_BACKENDS,
    _resolve_fft_backend,
    precompute_fft,
    fourier_multiply_kernel,
    ifft_field,
    make_fourier_accumulator,
    profile_to_3Dkernel,
    stacked_lyal_kernel,
    stacked_T_kernel,
)
from .spread  import spreading_excess_fast
from ..cosmo import T_adiab_fluctu
from ..couplings import S_alpha
from ..io.handler import Handler
from ..structs.radiation_profiles import RadiationProfiles, RadiationProfilesFStarGrid
from ..structs.parameters import Parameters
from ..structs.coeval_cube import CoevalCube
from ..structs.temporal_cube import TemporalCube
from ..structs.halo_catalog import HaloCatalog
from ..load_input_data.base import BaseLoader


_CODE_VERSION_CACHE = None


def _beorn_code_version() -> str:
    """Short identifier of the BEoRN source, for the painted-cache namespace.

    Returns the git short hash of the ``beorn`` package (plus ``-dirty`` when the
    working tree has uncommitted changes) so that a code fix that changes painting
    lands in a fresh cache namespace instead of silently reusing stale painted grids
    (the fix_plan_2026-09-03 finding 5 / §9d/§9g/§10 trap). Falls back to ``nogit``
    when git or the repo is unavailable (e.g. an installed wheel), in which case the
    namespace is stable and the operator is responsible for using fresh roots.
    """
    global _CODE_VERSION_CACHE
    if _CODE_VERSION_CACHE is not None:
        return _CODE_VERSION_CACHE
    version = "nogit"
    try:
        import subprocess
        import beorn
        pkg_dir = str(Path(beorn.__file__).resolve().parent)
        head = subprocess.check_output(
            ["git", "-C", pkg_dir, "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        dirty = subprocess.call(
            ["git", "-C", pkg_dir, "diff", "--quiet", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        version = head + ("-dirty" if dirty else "")
    except Exception:
        version = "nogit"
    _CODE_VERSION_CACHE = version
    return version


def _fft_worker_count(use_gpu: bool, cores: int) -> int:
    """Number of FFT worker threads, bounded so MPI ranks do not oversubscribe.

    The old code used ``workers=-1`` (all node CPUs) whenever ``cores <= 1``; under
    N MPI ranks per node that is an N-fold oversubscription (finding 7). Bound the
    count by the CPUs actually allocated to THIS rank -- ``SLURM_CPUS_PER_TASK`` when
    set, else the process CPU affinity, else the machine count -- divided among the
    ``cores`` multiprocessing workers.
    """
    if use_gpu:
        return 1
    cpt = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpt and cpt.isdigit():
        avail = int(cpt)
    elif hasattr(os, "sched_getaffinity"):
        avail = len(os.sched_getaffinity(0))
    else:
        avail = os.cpu_count() or 1
    return max(1, avail // max(1, cores))


def _checked_kernel_mean(kernel: np.ndarray) -> float:
    """Mean of a painting kernel, guarded for the renorm denominator (finding 7).

    ``renorm`` divides by ``mean(kernel)``. A **non-finite** mean signals NaN/Inf in
    the underlying profile -- real corruption -- so raise. A finite but non-positive
    mean, by contrast, occurs legitimately for a near-zero / mixed-sign profile (e.g.
    the X-ray temperature profile at high z, where net heating ~ 0): the kernel and
    its convolution contribution are both negligible there, so the caller skips that
    term instead of dividing by ~0. This function returns the mean (possibly <= 0);
    the caller checks ``> 0`` before using it.
    """
    kmean = float(np.mean(kernel))
    if not np.isfinite(kmean):
        raise FloatingPointError(
            f"kernel mean is {kmean} (non-finite); the source profile contains NaN/Inf."
        )
    return kmean


def _assert_grids_finite(z_index: int, zgrid: float, **grids: np.ndarray) -> None:
    """Raise if any painted grid holds NaN/Inf before excess spreading (finding 7).

    A non-finite cell here silently corrupts ``spreading_excess_fast`` (which
    renormalises by grid sums) and every downstream statistic, so fail loudly with
    the snapshot and field named rather than propagating garbage.
    """
    for name, grid in grids.items():
        if not np.isfinite(grid).all():
            n_bad = int((~np.isfinite(grid)).sum())
            raise FloatingPointError(
                f"{name} has {n_bad} non-finite cell(s) before excess spreading "
                f"at z_index={z_index} (z={zgrid:.3f})."
            )


def sigma_dex_for_mass(
    Mh: np.ndarray,
    sigma0: float,
    sigma1: float,
    mpiv: float,
    floor: float = 1e-3,
) -> np.ndarray:
    """Mass-dependent f_st scatter in dex (log10 space), per fit_thesan_fst.md section 6.

    sigma_dex(Mh) = sigma0 + sigma1 * log10(Mh / mpiv), clipped to a small positive floor
    so the lognormal sampler never receives a non-positive sigma. Callers that need the
    natural-log sigma for ``rng.lognormal`` must multiply the result by ``np.log(10.0)``.
    """
    Mh = np.asarray(Mh, dtype=float)
    return np.maximum(sigma0 + sigma1 * np.log10(Mh / mpiv), floor)


class PaintingCoordinator:
    """Orchestrate painting of 1D radiation profiles to 3D grids.

    The coordinator handles loading halo catalogs / density fields,
    dispatching painting work across processes (or MPI ranks), and
    writing the resulting :class:`CoevalCube` / :class:`TemporalCube`
    outputs.

    Attributes:
        parameters (Parameters): Simulation parameters.
        loader (BaseLoader): Loader class providing halo catalogs and density fields for each redshift.
        output_handler (Handler): IO handler used to save results.
        cache_handler (Handler|None): Optional cache for intermediate painted outputs.
    """

    @staticmethod
    def _profile_redshift_array(z_history) -> np.ndarray:
        """Materialize profile redshifts as a small in-memory array.

        Loaded profile objects may expose ``z_history`` either as a NumPy array
        or as an h5py Dataset. The coordinator only needs this small 1D vector
        for nearest-neighbor matching, so materializing it here keeps the rest
        of the large profile cube lazy.
        """
        return np.asarray(z_history[...]) if isinstance(z_history, h5py.Dataset) else np.asarray(z_history)

    @staticmethod
    def _profile_z_history(radiation_profiles) -> np.ndarray:
        """Profile redshift grid of a loaded profile object or of a path-only stand-in.

        MPI launches (``full_run_thesan.py``) hand ``paint_mpi`` a namespace carrying only
        ``_file_path``, so each rank loads the large cube itself; the small ``z_history``
        vector is then read straight from that file.
        """
        z_history = getattr(radiation_profiles, "z_history", None)
        if z_history is None:
            with h5py.File(radiation_profiles._file_path, "r") as f:
                return np.asarray(f["z_history"][()])
        return PaintingCoordinator._profile_redshift_array(z_history)

    @staticmethod
    def _output_redshift(z_history: np.ndarray, z: float) -> float:
        """Redshift a snapshot at loader redshift *z* is written under by ``paint_single``.

        ``paint_single`` names each CoevalCube after the nearest profile redshift, so every
        resume check must look for that name rather than the raw loader redshift
        (review_2026-09-14 finding 6).
        """
        return float(z_history[int(np.argmin(np.abs(z_history - z)))])

    @staticmethod
    def _small_profile_array(values) -> np.ndarray:
        """Materialize a small 1D HDF5-backed profile array when needed."""
        return np.asarray(values[...]) if isinstance(values, h5py.Dataset) else np.asarray(values)

    def _solver_grid_config(self):
        """Return the parameter section holding halo mass / alpha bin definitions."""
        return getattr(self.parameters, "solver", self.parameters.simulation)

    def _raise_if_halos_outside_profile_coverage(
        self,
        halo_catalog: HaloCatalog,
        mass_range: np.ndarray,
        zgrid: float,
    ) -> None:
        """Fail early when halos cannot be assigned to any precomputed mass/alpha bin."""
        if halo_catalog.size == 0:
            return

        solver_cfg = self._solver_grid_config()
        alpha_edges = self._small_profile_array(solver_cfg.halo_mass_accretion_alpha)
        alpha_indices = np.searchsorted(alpha_edges, halo_catalog.alphas, side="right") - 1
        alpha_ok = (alpha_indices >= 0) & (alpha_indices < alpha_edges.size - 1)
        alpha_indices_clipped = np.clip(alpha_indices, 0, alpha_edges.size - 2)

        supported_mass_min = np.full(halo_catalog.size, np.nan, dtype=float)
        supported_mass_max = np.full(halo_catalog.size, np.nan, dtype=float)
        supported_mass_min[alpha_ok] = mass_range[0, alpha_indices_clipped[alpha_ok]]
        supported_mass_max[alpha_ok] = mass_range[-1, alpha_indices_clipped[alpha_ok]]

        covered = alpha_ok & (halo_catalog.masses >= supported_mass_min) & (halo_catalog.masses < supported_mass_max)
        unsupported = np.where(~covered)[0]
        if unsupported.size == 0:
            return

        sample_details = []
        for halo_index in unsupported[:5]:
            mass = float(halo_catalog.masses[halo_index])
            alpha = float(halo_catalog.alphas[halo_index])
            if alpha_ok[halo_index]:
                alpha_bin = int(alpha_indices_clipped[halo_index])
                sample_details.append(
                    "halo[{idx}] mass={mass:.3e} Msol alpha={alpha:.3f} is outside the "
                    "supported mass range [{mass_min:.3e}, {mass_max:.3e}) Msol for "
                    "alpha bin [{alpha_min:.3f}, {alpha_max:.3f})".format(
                        idx=int(halo_index),
                        mass=mass,
                        alpha=alpha,
                        mass_min=float(supported_mass_min[halo_index]),
                        mass_max=float(supported_mass_max[halo_index]),
                        alpha_min=float(alpha_edges[alpha_bin]),
                        alpha_max=float(alpha_edges[alpha_bin + 1]),
                    )
                )
            else:
                sample_details.append(
                    "halo[{idx}] mass={mass:.3e} Msol alpha={alpha:.3f} is outside the "
                    "supported alpha range [{alpha_min:.3f}, {alpha_max:.3f})".format(
                        idx=int(halo_index),
                        mass=mass,
                        alpha=alpha,
                        alpha_min=float(alpha_edges[0]),
                        alpha_max=float(alpha_edges[-1]),
                    )
                )

        suggestion = (
            "Increase solver.halo_mass_bin_max and recompute the profiles, "
            "or narrow the halo_mass_accretion_alpha grid."
        )
        current_mass_bin_max = getattr(solver_cfg, "halo_mass_bin_max", None)
        unsupported_with_valid_alpha = unsupported[alpha_ok[unsupported]]
        if current_mass_bin_max is not None and unsupported_with_valid_alpha.size > 0:
            required_ratio = np.max(
                halo_catalog.masses[unsupported_with_valid_alpha]
                / supported_mass_max[unsupported_with_valid_alpha]
            )
            suggested_mass_bin_max = float(current_mass_bin_max) * float(required_ratio) * 1.1
            suggestion = (
                f"Increase solver.halo_mass_bin_max to at least {suggested_mass_bin_max:.3e} "
                "Msol and recompute the profiles, or narrow the halo_mass_accretion_alpha grid."
            )

        raise RuntimeError(
            f"Halo catalog at z={float(zgrid):.3f} contains {unsupported.size} halo(s) outside "
            "the precomputed mass/alpha coverage. Painting would later drop those halos and "
            "fail the halo-count invariant. Coverage is alpha-dependent even when the global "
            f"profile mass range [{float(np.min(mass_range)):.3e}, {float(np.max(mass_range)):.3e}] "
            f"Msol looks wide enough. Examples: {'; '.join(sample_details)}. {suggestion}"
        )

    def _nearest_profile_redshift_index(self, z_history: np.ndarray, z_index: int) -> int:
        """Return the nearest profile redshift index for a loader snapshot index."""
        z_history = self._profile_redshift_array(z_history)
        snap_z = float(self.loader.redshifts[z_index])
        if z_history.size == 1:
            return 0
        return int(np.argmin(np.abs(z_history - snap_z)))

    def _warn_if_profile_redshift_far(self, z_history: np.ndarray, profile_z_index: int, z_index: int) -> None:
        """Warn when the nearest profile redshift is far from the target snapshot."""
        z_history = self._profile_redshift_array(z_history)
        snap_z = float(self.loader.redshifts[z_index])
        profile_z = float(z_history[profile_z_index])
        if abs(profile_z - snap_z) > 0.5:
            self.logger.warning(
                f"Snapshot z={snap_z:.3f} is more than Δz=0.5 away from the nearest "
                f"profile redshift z={profile_z:.3f}. "
                "Consider adding more steps to solver.redshifts."
            )

    @staticmethod
    def _accumulate_bin_result(result, Grid_xHII, Grid_Temp, Grid_xal):
        """Add per-bin contribution arrays returned by paint_single_mass_bin into the running totals."""
        xHII_c, lyal_c, temp_c = result
        if xHII_c is not None:
            Grid_xHII += xHII_c
        if lyal_c is not None:
            Grid_xal += lyal_c
        if temp_c is not None:
            Grid_Temp += temp_c

    def _load_fstar_profiles_z_slice(self, profiles_path: Path, profile_z_index: int) -> RadiationProfilesFStarGrid:
        """Load only one redshift slice of f_st-grid profiles from disk.

        This avoids loading the full (mass, alpha, f_st, z) profile grid into memory.
        The returned object keeps a trailing z-dimension of length 1 so existing
        painting code can reuse the same indexing pattern by using `z_local=0`.
        """
        profiles_path = Path(profiles_path)
        with h5py.File(profiles_path, "r") as h5:
            r_grid_cell = h5["r_grid_cell"][...]
            r_lyal = h5["r_lyal"][...]
            f_st_grid = h5["f_st_grid"][...]

            z_all = h5["z_history"][...]
            z_val = float(z_all[profile_z_index])
            z_history = np.array([z_val], dtype=z_all.dtype)

            halo_mass_bins = h5["halo_mass_bins"][..., profile_z_index][..., None]
            R_bubble = h5["R_bubble"][..., profile_z_index][..., None]
            rho_xray = h5["rho_xray"][..., profile_z_index][..., None]
            rho_heat = h5["rho_heat"][..., profile_z_index][..., None]
            rho_alpha = h5["rho_alpha"][..., profile_z_index][..., None]

        # Use the coordinator parameters (small object) rather than materializing
        # Parameters from the HDF5 file.
        obj = RadiationProfilesFStarGrid(
            parameters=self.parameters,
            z_history=z_history,
            halo_mass_bins=halo_mass_bins,
            f_st_grid=f_st_grid,
            rho_xray=rho_xray,
            rho_heat=rho_heat,
            rho_alpha=rho_alpha,
            R_bubble=R_bubble,
            r_lyal=r_lyal,
            r_grid_cell=r_grid_cell,
        )
        obj._file_path = profiles_path
        return obj


    def _format_cache_value(self, value) -> str:
        """Format cache-key values into stable path-safe strings."""
        if value is None:
            return "none"
        if isinstance(value, float):
            return f"{value:.6g}"
        return str(value).replace("/", "-")

    def _snapshot_key(self, z_index: int) -> int:
        """Stable cache/RNG key for a painted snapshot: the raw snapshot number.

        The loader index ``z_index`` is not stable -- it depends on which snapshots
        are available and on the redshift range filter, so the same ``z_index`` can
        map to different physical snapshots between runs, colliding painted caches
        (fix_plan_2026-09-03 finding 5 / §9's Bug B). Loaders that expose
        ``snapshot_numbers`` (THESAN, merger-tree) are keyed by the raw snapshot
        number; other loaders fall back to ``z_index``.
        """
        snums = getattr(self.loader, "snapshot_numbers", None)
        if snums is not None:
            return int(snums[z_index])
        return int(z_index)

    def _raise_if_unexpected_empty_catalog(self, zgrid: float) -> None:
        """Raise when an empty halo catalog at low z is almost certainly a data error.

        For THESAN, halos are resolved well before z=20, so an empty catalog there
        means a truncated/misread group catalog rather than a genuine absence of
        sources -- painting empty grids would silently corrupt the run (finding 10).
        Non-THESAN loaders keep the old permissive behaviour.
        """
        is_thesan = getattr(self.loader, "thesan_h", None) is not None
        if is_thesan and zgrid < 20.0:
            raise ValueError(
                f"THESAN halo catalog is empty at z={zgrid:.2f} (< 20); this is a data "
                "error (truncated/misread group catalog), not a real absence of halos. "
                "Refusing to paint empty grids."
            )

    def _paint_cache_namespace(self, profiles: RadiationProfiles | RadiationProfilesFStarGrid) -> str:
        """Return the cache namespace for painted coeval outputs.

        The BEoRN code version is appended so a painting-code fix lands in a fresh
        namespace rather than reusing stale painted grids (finding 5).
        """
        code = _beorn_code_version()
        if isinstance(profiles, RadiationProfilesFStarGrid):
            source = self.parameters.source
            distribution = self._format_cache_value(getattr(source, "f_st_paint_distribution", "lognormal"))
            sigma0 = getattr(source, "f_st_paint_sigma0", None)
            if sigma0 is not None:
                sigma1 = self._format_cache_value(getattr(source, "f_st_paint_sigma1", 0.0))
                sigma_tag = f"sigma0_{self._format_cache_value(sigma0)}_sigma1_{sigma1}"
            else:
                sigma_tag = f"sigma_{self._format_cache_value(getattr(source, 'f_st_paint_sigma', 0.5))}"
            seed = self._format_cache_value(getattr(source, "f_st_paint_seed", None))
            beorn_hash = self.parameters.beorn_hash()
            return f"painted_output_fstar_dist_{distribution}_{sigma_tag}_seed_{seed}_{beorn_hash}_{code}"
        return f"painted_output_legacy_{code}"
    
    logger = logging.getLogger(__name__)

    def __init__(
            self,
            parameters: Parameters,
            loader: type[BaseLoader],
            output_handler: Handler,
            cache_handler: Handler = None,
            force_recompute: bool = False,
        ):
        """
        Initialize the Painter class with the given parameters.

        Args:
            parameters (Parameters): The parameters object containing cosmological and simulation parameters.
            loader (BaseLoader): The loader class responsible for providing halo catalogs and density fields.
            output_handler (Handler): The handler for saving the painted output data.
            cache_handler (Handler, optional): The handler for loading and saving cache data that can be reused between runs.
            force_recompute (bool): If True, repaint all snapshots even when output files already exist.
                Defaults to False (existing snapshots are reused).
        """
        self.parameters = parameters
        self.output_handler = output_handler
        self.cache_handler = cache_handler
        self.loader = loader
        self.snapshot_count = self.loader.redshifts.size
        self.force_recompute = force_recompute


    def paint_full(
        self,
        radiation_profiles: RadiationProfiles,
        redshift_subset: "list[float] | None" = None,
    ) -> TemporalCube:
        """Paint redshift snapshots and return a :class:`TemporalCube`.

        By default all snapshots known to the loader are painted.  Pass
        ``redshift_subset`` to paint only the snapshots nearest to the
        requested redshifts — useful when data is sparse or you want a
        quick run at a few selected epochs.

        The method chooses an MPI-enabled execution path when MPI is available;
        otherwise it runs a local loop.

        Args:
            radiation_profiles (RadiationProfiles): Precomputed 1D profiles.
            redshift_subset (list[float] | None): If given, only the
                **halo-bearing** snapshots nearest to each requested redshift
                are painted.  Density-only snapshots are excluded from
                matching.  A warning is emitted and the entry skipped when no
                halo snapshot is within Δz=1.  ``None`` (default) paints all
                snapshots.

        Returns:
            TemporalCube: HDF5-backed collection of painted 3D snapshots.
        """
        active_indices = self._resolve_painting_indices(redshift_subset)
        self.logger.info(self.parameters.summary_str())
        # Use MPI only when there are actually multiple ranks; a single-rank
        # MPICommExecutor runs futures in the main process, which causes HDF5
        # file-handle conflicts with the already-open TemporalCube file.
        if MPI_ENABLED and MPI.COMM_WORLD.Get_size() > 1:
            return self.paint_mpi(radiation_profiles, active_indices)
        else:
            return self.paint_simple_loop(radiation_profiles, active_indices)

    def resolve_painting_indices(
        self, redshift_subset: "list[float] | None"
    ) -> list:
        """Public form of :meth:`_resolve_painting_indices`.

        Callers that need to know *which* snapshots a later :meth:`paint_full` will
        touch — e.g. to precompute radiation profiles on exactly those redshifts —
        should use this rather than re-deriving the matching logic.
        """
        return self._resolve_painting_indices(redshift_subset)

    def _resolve_painting_indices(
        self, redshift_subset: "list[float] | None"
    ) -> list:
        """Return the loader snapshot indices to paint.

        If ``redshift_subset`` is ``None`` every snapshot is included.
        Otherwise, for each requested redshift the nearest **halo-bearing**
        snapshot is selected (density-only snapshots are excluded from
        matching).  A warning is emitted and the entry is skipped when no
        halo snapshot is within Δz=1.  Duplicates are removed and the result
        is sorted.
        """
        if redshift_subset is None:
            return list(range(self.snapshot_count))

        all_z = self.loader.redshifts
        # Indices that actually have a halo catalog attached.
        halo_indices = [
            i for i, cat in enumerate(self.loader.catalogs) if cat is not None
        ]
        if not halo_indices:
            self.logger.warning(
                "redshift_subset provided but the loader has no halo catalogs at any snapshot."
            )
            return []

        halo_z = all_z[halo_indices]
        indices = []
        for z_target in redshift_subset:
            nearest_pos = int(np.argmin(np.abs(halo_z - z_target)))
            i = halo_indices[nearest_pos]
            if abs(halo_z[nearest_pos] - z_target) > 1.0:
                self.logger.warning(
                    f"Requested z={z_target:.3f} has no halo snapshot within Δz=1.0 "
                    f"(nearest halo snapshot is z={halo_z[nearest_pos]:.3f}) — skipping."
                )
            elif i not in indices:
                indices.append(i)
        indices = sorted(indices)
        self.logger.info(
            f"redshift_subset: painting {len(indices)} of {self.snapshot_count} "
            f"available snapshot(s) ({len(halo_indices)} have halo catalogs)."
        )
        return indices


    def paint_mpi(self, radiation_profiles: RadiationProfiles, active_indices: list) -> TemporalCube|None:
        """MPI-enabled painting: distribute redshift snapshots across ranks.

        Only the master rank writes and returns the final HDF5 dataset; worker ranks perform painting and send partial results to be appended by the master. This function assumes an MPI communicator is available.

        Args:
            radiation_profiles (RadiationProfiles): Precomputed profiles.
            active_indices (list): Snapshot indices to paint (subset of range(snapshot_count)).

        Returns:
            TemporalCube: The assembled temporal cube (returned only on master).
        """
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()

        # barrier to ensure all processes reach this point before proceeding: this ensures that all prerequisites are met
        # probably optional
        MPI.COMM_WORLD.Barrier()

        self.logger.debug(f"Starting painter process on rank {rank}.")
        if rank == 0:
            self.logger.info(f"Setting up {comm.Get_size()} painting processes for MPI.")
            cube = TemporalCube.create_empty(
                self.parameters,
                self.output_handler.file_root,
                **self.output_handler.write_kwargs
            )
            # Test the profile-matched name paint_single writes, as paint_simple_loop does; the raw
            # loader redshift misses files whenever the two grids differ (review_2026-09-14 finding 6).
            z_history = self._profile_z_history(radiation_profiles)
            output_z = {i: self._output_redshift(z_history, self.loader.redshifts[i]) for i in active_indices}
            if self.force_recompute:
                missing_indices = list(active_indices)
                n_cached = sum(
                    1 for i in active_indices
                    if cube.snapshot_path(output_z[i]).exists()
                )
                if n_cached:
                    self.logger.info(
                        f"force_recompute=True: repainting {n_cached} already-present snapshot(s) "
                        f"plus {len(active_indices) - n_cached} new snapshot(s)."
                    )
            else:
                missing_indices = [
                    i for i in active_indices
                    if not cube.snapshot_path(output_z[i]).exists()
                ]
                n_cached = len(active_indices) - len(missing_indices)
                if n_cached:
                    self.logger.info(
                        f"Found {n_cached} already-painted snapshot(s) — skipping "
                        f"(set force_recompute=True to repaint them)."
                    )
            self.logger.info(
                f"Submitting {len(missing_indices)}/{self.snapshot_count} snapshot(s) to MPI workers."
            )
        else:
            missing_indices = None

        missing_indices = comm.bcast(missing_indices, root=0)

        # since workers load radiation profiles from file, ensure the file exists
        if radiation_profiles._file_path is None:
            self.output_handler.write_file(self.parameters, radiation_profiles)

        with MPICommExecutor(comm) as executor:
            if executor is not None:
                futures = {
                    executor.submit(self.paint_single, index, profiles_path=radiation_profiles._file_path): index
                    for index in missing_indices
                }

                if rank == 0:
                    for future in as_completed(futures):
                        loop_index = futures[future]
                        grid_data = future.result()
                        self.logger.info(
                            "Received finished snapshot from worker for z_index=%d (z=%.2f). Appending to temporal output.",
                            loop_index,
                            float(grid_data.z),
                        )
                        cube.append(grid_data, loop_index)
                        self.logger.info(
                            "Appended snapshot to temporal output for z_index=%d (z=%.2f).",
                            loop_index,
                            float(grid_data.z),
                        )

                    self.logger.info(f"Painting of {self.snapshot_count} snapshots done.")
                    return TemporalCube.read(file_path=cube._file_path, parameters=self.parameters)

        return None


    def paint_simple_loop(self, radiation_profiles: RadiationProfiles, active_indices: list) -> TemporalCube:
        """Paint snapshots in a single (possibly multi-process) loop.

        Creates the ``igm_data_*/`` output directory and iterates over
        redshift snapshots.  Snapshots whose ``CoevalCube_z{z:.3f}.h5`` file
        already exists are skipped unless ``force_recompute=True`` was passed
        to the constructor, allowing interrupted runs to resume automatically.

        Args:
            radiation_profiles (RadiationProfiles): Precomputed profiles.
            active_indices (list): Snapshot indices to paint (subset of range(snapshot_count)).

        Returns:
            TemporalCube: The assembled temporal cube loaded from the output directory.
        """
        cube = TemporalCube.create_empty(
            self.parameters,
            self.output_handler.file_root,
            **self.output_handler.write_kwargs
        )

        self.logger.info(
            f"Painting profiles onto grid for {len(active_indices)} of "
            f"{self.snapshot_count} redshift snapshots. "
            f"Using {self.parameters.simulation.cores} processes on a single node."
        )

        with tqdm(active_indices, **TQDM_KWARGS) as pbar:
            for loop_index in pbar:
                z = self.loader.redshifts[loop_index]
                z_history = self._profile_redshift_array(radiation_profiles.z_history)
                # Use the profile-matched redshift for the filename check: paint_single
                # writes CoevalCube with z=zgrid (nearest profile z), so we must look
                # for that name rather than the raw loader redshift which may differ.
                profile_z_index = int(np.argmin(np.abs(z_history - z)))
                zgrid = float(z_history[profile_z_index])
                pbar.set_postfix(z=f"{zgrid:.3f}", refresh=False)
                if cube.snapshot_path(zgrid).exists():
                    if self.force_recompute:
                        self.logger.info(f"Found painted output for z={zgrid:.3f} — repainting (force_recompute=True).")
                    else:
                        self.logger.info(f"Found painted output for z={zgrid:.3f} — skipping (set force_recompute=True to repaint).")
                        continue
                grid_data = self.paint_single(loop_index, radiation_profiles)
                cube.append(grid_data, loop_index)

        self.logger.info(f"Painting of {len(active_indices)} snapshots done.")
        return TemporalCube.read(file_path=cube._file_path, parameters=self.parameters)


    def paint_single(self, z_index: int, profiles: RadiationProfiles = None, profiles_path: Path = None) -> CoevalCube:
        """Paint a single redshift snapshot into a :class:`CoevalCube`.

        The method loads (or receives) the radiation profiles, dispatches per-mass-bin
        painting tasks and performs post-processing (excess spreading,
        background addition, and derived-field computation).

        Args:
            z_index (int): Index of the snapshot to paint.
            profiles (RadiationProfiles|None): Profiles object (optional).
            profiles_path (Path|None): Path to on-disk profiles (used by MPI workers) (optional).

        Returns:
            CoevalCube: Painted coeval cube for the requested snapshot.

        Notes:
            This method requires the information about the radiation profiles. It needs to be passed either as an object or as a path from which to load it.
        """
        if profiles is None and profiles_path is None:
            raise ValueError("Either profiles or profiles_path must be provided to paint_single.")
        if profiles is None:
            # Detect f_st-grid profile files by dataset presence and slice-load only the needed z.
            try:
                with h5py.File(profiles_path, "r") as h5:
                    is_fstar = "f_st_grid" in h5
                    if is_fstar:
                        profile_z_index = self._nearest_profile_redshift_index(h5["z_history"][...], z_index)
            except (OSError, KeyError):
                # OSError: not an HDF5 file / unreadable; KeyError: missing z_history.
                # Any other exception is a real bug and should propagate (finding 7).
                is_fstar = False
            if is_fstar:
                profiles = self._load_fstar_profiles_z_slice(profiles_path, profile_z_index)
            else:
                profiles = RadiationProfiles.read(profiles_path)

        if isinstance(profiles, RadiationProfilesFStarGrid):
            return self.paint_single_fstar(z_index, profiles)

        if self.cache_handler:
            try:
                grid_data = self.cache_handler.load_file(
                    self.parameters, 
                    CoevalCube, 
                    snapshot=self._snapshot_key(z_index),
                    cache_namespace=self._paint_cache_namespace(profiles)
                )
                self.logger.info(f"Found painted output in cache for {z_index=}. Skipping.")
                grid_data.to_arrays()
                return grid_data

            except FileNotFoundError:
                # there is no cache or the cache does not contain the halo catalog - compute it fresh
                self.logger.debug("Painted output not found in cache. Processing now")


        iteration_start_time = time.time()
        zero_grid = np.zeros((self.parameters.simulation.Ncell, self.parameters.simulation.Ncell, self.parameters.simulation.Ncell))

        halo_catalog = self.loader.load_halo_catalog(z_index)
        delta_b = self.loader.load_density_field(z_index)

        if profiles.z_history.size == 1:
            profile_z_index = 0
        else:
            # Find the profile index whose redshift is nearest to this snapshot's redshift.
            # When solver.redshifts and simulation.snapshot_redshifts are the same grid this is a
            # direct lookup; when snapshot_redshifts is a coarser subset the nearest
            # profile step is used.
            profile_z_index = self._nearest_profile_redshift_index(profiles.z_history, z_index)
        self._warn_if_profile_redshift_far(profiles.z_history, profile_z_index, z_index)

        zgrid = profiles.z_history[profile_z_index]
        mass_range = profiles.halo_mass_bins[..., profile_z_index]
        solver_cfg = self._solver_grid_config()

        # log some information about the current "paintable range"
        alphas = solver_cfg.halo_mass_accretion_alpha
        self.logger.debug(
            f"Got {mass_range.shape[0]}x{mass_range.shape[1]} profiles. Range: "
            f"alpha={alphas[0]:.2f} [{mass_range[...,0].min():.2e} - {mass_range[..., 0].max():.2e} Msun] and "
            f"alpha={alphas[-1]:.2f} [{mass_range[...,-1].min():.2e} - {mass_range[..., -1].max():.2e} Msun]."
        )

        # # TODO - describe the relevance of coef
        # coef = constants.rhoc0 * self.parameters.cosmology.h0 ** 2 * self.parameters.cosmology.Ob * (1 + zgrid) ** 3 * constants.M_sun / constants.cm_per_Mpc ** 3 / constants.m_H


        # since we want to paint the halo profiles in grouped mass bins, we need to know which halos are in which mass bin
        # but there are a few short-circuits:
        # 1. if there are no halos at all -> skip the painting
        # 2. if there are halos but they lie outside the mass range -> raise an error

        if halo_catalog.masses.size == 0:
            self._raise_if_unexpected_empty_catalog(float(zgrid))
            self.logger.info(f'No halos at z={zgrid:.2f}. Returning empty grids.')
            grid_data = CoevalCube(
                parameters=self.parameters,
                z=zgrid,
                delta_b=delta_b,
                Grid_Temp=T_adiab_fluctu(zgrid, self.parameters, delta_b),
                Grid_xHII=zero_grid.copy(),
                Grid_xal=zero_grid.copy(),
            )
            return grid_data

        self._raise_if_halos_outside_profile_coverage(halo_catalog, mass_range, zgrid)

        self.logger.info(f'Painting {halo_catalog.size} halos at {zgrid=:.2f} ({z_index=:.0f}).')

        nGrid = self.parameters.simulation.Ncell
        store_grids = self.parameters.simulation.store_grids
        cores = self.parameters.simulation.cores
        fft_backend = _resolve_fft_backend(self.parameters.simulation.fft_backend)
        # GPU backends (jax/torch) run bins serially in the main process; the GPU
        # provides internal parallelism for each FFT.  CPU numpy uses ProcessPoolExecutor.
        use_gpu = fft_backend in _GPU_BACKENDS
        use_multiprocess = cores > 1 and not use_gpu
        fft_workers = _fft_worker_count(use_gpu, cores)

        # Fourier-space accumulators: contributions from all bins are summed here,
        # and exactly 3 inverse FFTs are performed at the end (regardless of N_bins).
        fourier_shape = (nGrid, nGrid, nGrid // 2 + 1)
        accum_xHII = make_fourier_accumulator(fourier_shape, fft_backend) if "Grid_xHII" in store_grids else None
        accum_lyal  = make_fourier_accumulator(fourier_shape, fft_backend) if "Grid_xal"  in store_grids else None
        accum_temp  = make_fourier_accumulator(fourier_shape, fft_backend) if "Grid_Temp" in store_grids else None

        def _add_fourier(result):
            nonlocal accum_xHII, accum_lyal, accum_temp
            fa_x, fa_l, fa_t = result
            if fa_x is not None and accum_xHII is not None:
                accum_xHII = accum_xHII + fa_x
            if fa_l is not None and accum_lyal is not None:
                accum_lyal = accum_lyal + fa_l
            if fa_t is not None and accum_temp is not None:
                accum_temp = accum_temp + fa_t

        futures = []
        total_halos = 0
        executor = ProcessPoolExecutor(max_workers=cores) if use_multiprocess else None

        alpha_indices = range(len(solver_cfg.halo_mass_accretion_alpha) - 1)
        mass_indices = range(len(solver_cfg.halo_mass_bins) - 1)

        self.logger.debug(
            f"Fourier-accumulation painting: backend={fft_backend!r}, "
            f"{'GPU serial' if use_gpu else f'{cores} workers' if use_multiprocess else 'serial CPU'}."
        )
        start_time = time.time()

        try:
            for alpha_index, mass_index, bin_catalog, bin_count, _ in self._iter_bin_assignments(
                    halo_catalog, mass_range, alpha_indices, mass_indices, solver_cfg):
                total_halos += bin_count

                profiles_of_bin = profiles.profiles_of_halo_bin(profile_z_index, alpha_index, mass_index)
                assert not np.any(np.isnan(profiles_of_bin[0])), "R_bubble at the current range seem to be malformed (got nan values)"
                assert not np.any(np.isnan(profiles_of_bin[1])), "rho_alpha at the current range seem to be malformed (got nan values)"
                assert not np.any(np.isnan(profiles_of_bin[2])), "rho_heat at the current range seem to be malformed (got nan values)"

                radial_grid = profiles.r_grid_cell[:] / (1 + zgrid)  # pMpc/h
                kwargs = {
                    "halo_catalog": bin_catalog,
                    "z": zgrid,
                    "radial_grid": radial_grid,
                    "r_lyal": profiles.r_lyal[:],
                    "profiles_of_bin": profiles_of_bin,
                    "store_grids": store_grids,
                }

                if executor is not None:
                    f = executor.submit(self.paint_single_mass_bin, **kwargs)
                    futures.append(f)
                else:
                    _add_fourier(self.paint_single_mass_bin(**kwargs))

            if futures:
                for future in as_completed(futures):
                    _add_fourier(future.result())
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        total_halos += self._knot_dropped_weight
        assert np.isclose(total_halos, halo_catalog.size, rtol=0, atol=1e-6 * max(halo_catalog.size, 1)), (
            f"Number of painted halos ({total_halos}) does not match the halo catalog size "
            f"({halo_catalog.size}). {halo_catalog.size - total_halos} halo(s) fell outside "
            f"all mass/alpha bins. Catalog mass range: "
            f"[{halo_catalog.masses.min():.3e}, {halo_catalog.masses.max():.3e}] M☉ — "
            f"profile bins cover [{self.parameters.solver.halo_mass_bin_min:.3e}, "
            f"{self.parameters.solver.halo_mass_bin_max:.3e}] M☉. "
            "Widen halo_mass_bin_min/max in the parameters and recompute profiles "
            "(force_recompute=True)."
        )
        if accum_temp is not None:
            fa_bh = self._paint_black_holes(halo_catalog, profiles, profile_z_index, float(zgrid),
                                            fft_backend, fft_workers)
            if fa_bh is not None:
                accum_temp = accum_temp + fa_bh

        # 3 inverse FFTs total — regardless of how many mass bins were processed.
        Grid_xHII = ifft_field(accum_xHII, (nGrid, nGrid, nGrid), backend=fft_backend, workers=fft_workers) if accum_xHII is not None else zero_grid.copy()
        Grid_xal  = ifft_field(accum_lyal,  (nGrid, nGrid, nGrid), backend=fft_backend, workers=fft_workers) if accum_lyal  is not None else zero_grid.copy()
        Grid_Temp = ifft_field(accum_temp,  (nGrid, nGrid, nGrid), backend=fft_backend, workers=fft_workers) if accum_temp  is not None else zero_grid.copy()

        self.logger.info(f'Profile painting took {timedelta(seconds=time.time() - start_time)}.')

        ## Excess spreading
        _assert_grids_finite(z_index, float(zgrid), Grid_xHII=Grid_xHII, Grid_xal=Grid_xal, Grid_Temp=Grid_Temp)
        start_time = time.time()
        Grid_xHII = spreading_excess_fast(self.parameters, Grid_xHII)

        self.logger.info(f'Redistributing excess photons from the overlapping regions took {timedelta(seconds=time.time() - start_time)}.')

        ## Post processing of the already filled grids
        start_time = time.time()

        # take into account the background temperature
        Grid_Temp += T_adiab_fluctu(zgrid, self.parameters, delta_b)

        # Enforce a minimum ionization fraction
        Grid_xHII[Grid_xHII < self.parameters.source.min_xHII_value] = self.parameters.source.min_xHII_value

        # Include fluctuations
        if self.parameters.simulation.compute_s_alpha_fluctuations:
            self.logger.debug('Including Salpha fluctuations in dTb')
            Grid_xal *= S_alpha(zgrid, Grid_Temp, 1 - Grid_xHII) / (4 * np.pi)
            # We divide by 4pi to go to sr**-1 units
        else:
            self.logger.debug('NOT including Salpha fluctuations in dTb')
            Grid_xal *= S_alpha(zgrid, np.mean(Grid_Temp), 1 - np.mean(Grid_xHII)) / (4 * np.pi)


        # if Rsmoothing > 0:
        #     self.logger.info(f'Smoothing the fields with {Rsmoothing=}')
        #     Grid_xal = smooth_field(Grid_xal, Rsmoothing, LBox, nGrid)
        #     Grid_Temp = smooth_field(Grid_Temp, Rsmoothing, LBox, nGrid)
        #     #Grid_xHII = smooth_field(Grid_xHII, Rsmoothing, LBox, nGrid)
        #     #delta_b   = smooth_field(delta_b, Rsmoothing, LBox, nGrid)
        #     # TODO - why are the other fields not smoothed?


        self.logger.info(f'Postprocessing of the grids took {timedelta(seconds=time.time() - start_time)}.')
        self.logger.info(f'Current snapshot took {timedelta(seconds=time.time() - iteration_start_time)}.')

        grid_data = CoevalCube(
            parameters = self.parameters,
            z = zgrid,
            delta_b = delta_b,
            Grid_Temp = Grid_Temp,
            Grid_xHII = Grid_xHII,
            Grid_xal = Grid_xal,
        )

        if self.cache_handler:
            self.logger.info(
                "Writing painted snapshot to cache for z_index=%d (z=%.2f).",
                z_index,
                float(zgrid),
            )
            self.cache_handler.write_file(
                self.parameters, 
                grid_data, 
                snapshot=self._snapshot_key(z_index),
                cache_namespace=self._paint_cache_namespace(profiles)
            )
            self.logger.info(
                "Finished writing painted snapshot to cache for z_index=%d (z=%.2f).",
                z_index,
                float(zgrid),
            )
        return grid_data
    
    def paint_single_fstar(self, z_index: int, profiles: RadiationProfilesFStarGrid) -> CoevalCube:
        """Paint a single snapshot using stochastic per-halo f_st sampling."""
        if self.cache_handler:
            try:
                grid_data = self.cache_handler.load_file(
                    self.parameters, 
                    CoevalCube, 
                    snapshot=self._snapshot_key(z_index),
                    cache_namespace=self._paint_cache_namespace(profiles)
                )
                self.logger.info(f"Found painted output in cache for {z_index=}. Skipping.")
                grid_data.to_arrays()
                return grid_data
            except FileNotFoundError:
                self.logger.debug("Painted output not found in cache. Processing now")
    
        iteration_start_time = time.time()
        zero_grid = np.zeros((
            self.parameters.simulation.Ncell,
            self.parameters.simulation.Ncell,
            self.parameters.simulation.Ncell
        ))

        halo_catalog = self.loader.load_halo_catalog(z_index)
        delta_b = self.loader.load_density_field(z_index)

        if profiles.z_history.size == 1:
            profile_z_index = 0
        else:
            profile_z_index = self._nearest_profile_redshift_index(profiles.z_history, z_index)
        self._warn_if_profile_redshift_far(profiles.z_history, profile_z_index, z_index)
        zgrid = profiles.z_history[profile_z_index]
        mass_range = profiles.halo_mass_bins[..., profile_z_index]
        solver_cfg = self._solver_grid_config()

        rng = self._make_f_st_rng(z_index)  # create a random number generator for sampling f_st values, seeded by the redshift index to ensure reproducibility

        alphas = solver_cfg.halo_mass_accretion_alpha
        self.logger.debug(
            f"Got {mass_range.shape[0]}x{mass_range.shape[1]} profile-bin edges. Range: "
            f"alpha={alphas[0]:.2f} [{mass_range[...,0].min():.2e} - {mass_range[..., 0].max():.2e} Msun] and "
            f"alpha={alphas[-1]:.2f} [{mass_range[...,-1].min():.2e} - {mass_range[..., -1].max():.2e} Msun]."
        )

        if halo_catalog.masses.size == 0:
            self._raise_if_unexpected_empty_catalog(float(zgrid))
            self.logger.info(f'No halos at z={float(zgrid):.2f}. Returning empty grids.')
            return CoevalCube(
                parameters=self.parameters,
                z=zgrid,
                delta_b=delta_b,
                Grid_Temp=T_adiab_fluctu(zgrid, self.parameters, delta_b),
                Grid_xHII=zero_grid.copy(),
                Grid_xal=zero_grid.copy(),
            )

        self._raise_if_halos_outside_profile_coverage(halo_catalog, mass_range, zgrid)
        self._raise_if_f_st_outside_profile_coverage(profiles.f_st_grid)

        self.logger.info(f'Painting {halo_catalog.size} halos at {zgrid=:.2f} ({z_index=:.0f}) using stochastic f_st sampling.')

        nGrid = self.parameters.simulation.Ncell
        store_grids = self.parameters.simulation.store_grids
        cores = self.parameters.simulation.cores
        fft_backend = _resolve_fft_backend(self.parameters.simulation.fft_backend)
        use_gpu = fft_backend in _GPU_BACKENDS
        use_multiprocess = cores > 1 and not use_gpu
        fft_workers = _fft_worker_count(use_gpu, cores)

        fourier_shape = (nGrid, nGrid, nGrid // 2 + 1)
        accum_xHII = make_fourier_accumulator(fourier_shape, fft_backend) if "Grid_xHII" in store_grids else None
        accum_lyal  = make_fourier_accumulator(fourier_shape, fft_backend) if "Grid_xal"  in store_grids else None
        accum_temp  = make_fourier_accumulator(fourier_shape, fft_backend) if "Grid_Temp" in store_grids else None

        def _add_fourier(result):
            nonlocal accum_xHII, accum_lyal, accum_temp
            fa_x, fa_l, fa_t = result
            if fa_x is not None and accum_xHII is not None:
                accum_xHII = accum_xHII + fa_x
            if fa_l is not None and accum_lyal is not None:
                accum_lyal = accum_lyal + fa_l
            if fa_t is not None and accum_temp is not None:
                accum_temp = accum_temp + fa_t

        futures = []
        total_halos = 0
        executor = ProcessPoolExecutor(max_workers=cores) if use_multiprocess else None

        alpha_indices = range(len(solver_cfg.halo_mass_accretion_alpha) - 1)
        mass_indices = range(len(solver_cfg.halo_mass_bins) - 1)

        self.logger.debug(
            f"Fourier-accumulation painting (fstar): backend={fft_backend!r}, "
            f"{'GPU serial' if use_gpu else f'{cores} workers' if use_multiprocess else 'serial CPU'}."
        )
        start_time = time.time()

        try:
          if self._mass_interpolation_active():
            # v2: f_st is sampled once per halo for the whole catalog (same seeded rng), then
            # each halo's weight is split between its two mass nodes; within a node the halos
            # are grouped by their f_st profile slice.
            all_f_st_indices = self._nearest_f_st_indices(
                self._sample_f_st_for_halos(halo_catalog.masses, rng), profiles.f_st_grid)
            for alpha_index, mass_index, bin_catalog, _, members in self._iter_bin_assignments(
                    halo_catalog, mass_range, alpha_indices, mass_indices, solver_cfg):
                f_idx = all_f_st_indices[members]
                for f_st_index in np.unique(f_idx):
                    sub_catalog = bin_catalog.at_indices(np.where(f_idx == f_st_index)[0])
                    total_halos += sub_catalog.weight_sum
                    profiles_of_bin = profiles.profiles_of_halo_bin(
                        profile_z_index, alpha_index, mass_index, int(f_st_index))
                    assert not np.any(np.isnan(profiles_of_bin[0])), "R_bubble at the current range seem to be malformed (got nan values)"
                    assert not np.any(np.isnan(profiles_of_bin[1])), "rho_alpha at the current range seem to be malformed (got nan values)"
                    assert not np.any(np.isnan(profiles_of_bin[2])), "rho_heat at the current range seem to be malformed (got nan values)"
                    kwargs = {
                        "halo_catalog": sub_catalog,
                        "z": zgrid,
                        "radial_grid": profiles.r_grid_cell[:] / (1 + zgrid),
                        "r_lyal": profiles.r_lyal[:],
                        "profiles_of_bin": profiles_of_bin,
                        "store_grids": store_grids,
                    }
                    if executor is not None:
                        futures.append(executor.submit(self.paint_single_mass_bin, **kwargs))
                    else:
                        _add_fourier(self.paint_single_mass_bin(**kwargs))
            total_halos += self._knot_dropped_weight
          else:
            for alpha_index in alpha_indices:
                loop_alpha_range = [
                    solver_cfg.halo_mass_accretion_alpha[alpha_index],
                    solver_cfg.halo_mass_accretion_alpha[alpha_index + 1]
                ]

                for mass_index in mass_indices:
                    loop_mass_range = [
                        mass_range[mass_index, alpha_index],
                        mass_range[mass_index + 1, alpha_index]
                    ]

                    halo_indices = halo_catalog.get_halo_indices(loop_alpha_range, loop_mass_range)
                    if halo_indices.size == 0:
                        continue

                    halo_subset = halo_catalog.at_indices(halo_indices)

                    sampled_f_st = self._sample_f_st_for_halos(halo_subset.masses, rng)
                    f_st_indices = self._nearest_f_st_indices(sampled_f_st, profiles.f_st_grid)

                    self.logger.debug(
                        "Sampled f_st for %d halos in mass bin %d / alpha bin %d; using %d unique profile slices.",
                        halo_subset.size,
                        mass_index,
                        alpha_index,
                        np.unique(f_st_indices).size,
                    )

                    for f_st_index in np.unique(f_st_indices):
                        subhalo_local_indices = np.where(f_st_indices == f_st_index)[0]
                        if subhalo_local_indices.size == 0:
                            continue

                        total_halos += subhalo_local_indices.size

                        profiles_of_bin = profiles.profiles_of_halo_bin(
                            profile_z_index,
                            alpha_index,
                            mass_index,
                            int(f_st_index)
                        )

                        assert not np.any(np.isnan(profiles_of_bin[0])), "R_bubble at the current range seem to be malformed (got nan values)"
                        assert not np.any(np.isnan(profiles_of_bin[1])), "rho_alpha at the current range seem to be malformed (got nan values)"
                        assert not np.any(np.isnan(profiles_of_bin[2])), "rho_heat at the current range seem to be malformed (got nan values)"

                        radial_grid = profiles.r_grid_cell[:] / (1 + zgrid)

                        kwargs = {
                            "halo_catalog": halo_subset.at_indices(subhalo_local_indices),
                            "z": zgrid,
                            "radial_grid": radial_grid,
                            "r_lyal": profiles.r_lyal[:],
                            "profiles_of_bin": profiles_of_bin,
                            "store_grids": store_grids,
                        }

                        if executor is not None:
                            f = executor.submit(self.paint_single_mass_bin, **kwargs)
                            futures.append(f)
                        else:
                            _add_fourier(self.paint_single_mass_bin(**kwargs))

            if futures:
                for future in as_completed(futures):
                    _add_fourier(future.result())
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        assert np.isclose(total_halos, halo_catalog.size, rtol=0, atol=1e-6 * max(halo_catalog.size, 1)), (
            f"Number of painted halos ({total_halos}) does not match the halo catalog size ({halo_catalog.size})."
        )

        self.logger.info(f'Profile painting took {timedelta(seconds=time.time() - start_time)}.')

        Grid_xHII = ifft_field(accum_xHII, (nGrid, nGrid, nGrid), backend=fft_backend, workers=fft_workers) if accum_xHII is not None else zero_grid.copy()
        Grid_xal  = ifft_field(accum_lyal,  (nGrid, nGrid, nGrid), backend=fft_backend, workers=fft_workers) if accum_lyal  is not None else zero_grid.copy()
        Grid_Temp = ifft_field(accum_temp,  (nGrid, nGrid, nGrid), backend=fft_backend, workers=fft_workers) if accum_temp  is not None else zero_grid.copy()

        _assert_grids_finite(z_index, float(zgrid), Grid_xHII=Grid_xHII, Grid_xal=Grid_xal, Grid_Temp=Grid_Temp)
        start_time = time.time()
        Grid_xHII = spreading_excess_fast(self.parameters, Grid_xHII)
        self.logger.info(f'Redistributing excess photons from the overlapping regions took {timedelta(seconds=time.time() - start_time)}.')

        start_time = time.time()

        Grid_Temp += T_adiab_fluctu(zgrid, self.parameters, delta_b)
        Grid_xHII[Grid_xHII < self.parameters.source.min_xHII_value] = self.parameters.source.min_xHII_value

        if self.parameters.simulation.compute_s_alpha_fluctuations:
            self.logger.debug('Including Salpha fluctuations in dTb')
            Grid_xal *= S_alpha(zgrid, Grid_Temp, 1 - Grid_xHII) / (4 * np.pi)
        else:
            self.logger.debug('NOT including Salpha fluctuations in dTb')
            Grid_xal *= S_alpha(zgrid, np.mean(Grid_Temp), 1 - np.mean(Grid_xHII)) / (4 * np.pi)

        self.logger.info(f'Postprocessing of the grids took {timedelta(seconds=time.time() - start_time)}.')
        self.logger.info(f'Current snapshot took {timedelta(seconds=time.time() - iteration_start_time)}.')

        grid_data = CoevalCube(
            parameters=self.parameters,
            z=zgrid,
            delta_b=delta_b,
            Grid_Temp=Grid_Temp,
            Grid_xHII=Grid_xHII,
            Grid_xal=Grid_xal,
        )

        if self.cache_handler:
            self.logger.info(
                "Writing painted snapshot to cache for z_index=%d (z=%.2f).",
                z_index,
                float(zgrid),
            )
            self.cache_handler.write_file(
                self.parameters, 
                grid_data, 
                snapshot=self._snapshot_key(z_index),
                cache_namespace=self._paint_cache_namespace(profiles)
            )
            self.logger.info(
                "Finished writing painted snapshot to cache for z_index=%d (z=%.2f).",
                z_index,
                float(zgrid),
            )

        return grid_data
    
    def _sample_f_st_for_halos(self, halo_masses: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Sample one stellar-fraction value per halo for f_st-grid painting.

        Optional source parameters:
        - f_st_paint_distribution: 'lognormal', 'normal', or 'uniform'
        - f_st_paint_sigma: constant scatter, used when f_st_paint_sigma0 is None
        - f_st_paint_sigma0, f_st_paint_sigma1, f_st_paint_sigma_mpiv: mass-dependent
          scatter (lognormal distribution only) -- sigma_dex(Mh) = f_st_paint_sigma0 +
          f_st_paint_sigma1 * log10(Mh / f_st_paint_sigma_mpiv), see sigma_dex_for_mass()
          and fit_thesan_fst.md section 6. Falls back to the constant f_st_paint_sigma when
          f_st_paint_sigma0 is None. Setting f_st_paint_sigma0 with a 'normal' or
          'uniform' distribution, or a non-zero f_st_paint_sigma1 without
          f_st_paint_sigma0, raises ValueError instead of being silently ignored.
        - f_st_paint_min
        - f_st_paint_max
        - f_st_paint_seed

        Defaults:
        - distribution = 'lognormal'
        - sigma = 0.5 (constant, mass-independent)
        - clipping range = [f_st_grid_min, f_st_grid_max]

        Args:
            halo_masses (np.ndarray): Per-halo mass [Msun/h], one entry per halo to sample.
                Must be finite and positive. The values set the scatter only when
                ``f_st_paint_sigma0`` is set, in which case the lognormal width is evaluated
                per halo from its actual mass.
            rng (np.random.Generator): Snapshot-seeded RNG (see ``_make_f_st_rng``).

        Raises:
            ValueError: If any halo mass is zero, negative or non-finite, or if the scatter
                configuration is inconsistent (see above).
        """
        halo_masses = np.asarray(halo_masses, dtype=float)
        bad_mass = ~(np.isfinite(halo_masses) & (halo_masses > 0))
        if np.any(bad_mass):
            raise ValueError(
                f"{int(bad_mass.sum())} of {halo_masses.size} halo mass(es) are zero, negative "
                "or non-finite; refusing to sample f_st for them."
            )
        halo_count = halo_masses.size
        source = self.parameters.source
        distribution = getattr(source, "f_st_paint_distribution", "lognormal").lower()
        sigma = float(getattr(source, "f_st_paint_sigma", 0.5))
        sigma0 = getattr(source, "f_st_paint_sigma0", None)
        sigma1 = float(getattr(source, "f_st_paint_sigma1", 0.0))
        sigma_mpiv = float(getattr(source, "f_st_paint_sigma_mpiv", 1e11))
        f_st_center = float(source.f_st)
        f_st_min, f_st_max = self._f_st_paint_bounds()

        if sigma0 is not None and distribution != "lognormal":
            raise ValueError(
                f"f_st_paint_sigma0 is set, but mass-dependent scatter is only defined for the "
                f"'lognormal' distribution, not {distribution!r}. Unset f_st_paint_sigma0 "
                "(and f_st_paint_sigma1) or switch to 'lognormal'."
            )
        if sigma0 is None and sigma1 != 0.0:
            raise ValueError(
                f"f_st_paint_sigma1={sigma1} is set without f_st_paint_sigma0; the "
                "mass-dependent scatter needs both. Set f_st_paint_sigma0, or leave "
                "f_st_paint_sigma1 at 0."
            )

        if f_st_center <= 0:
            raise ValueError("parameters.source.f_st must be > 0 for stochastic f_st painting")
        if f_st_min <= 0 or f_st_max <= 0:
            raise ValueError("f_st painting bounds must be > 0")
        if f_st_max > 1.0:
            raise ValueError(f"f_st_paint_max={f_st_max} exceeds 1.0, which is unphysical for a stellar fraction")
        if f_st_min >= f_st_max:
            raise ValueError("f_st_paint_min must be smaller than f_st_paint_max")

        if distribution == "lognormal":
            if sigma0 is not None:
                sigma_nat = sigma_dex_for_mass(halo_masses, float(sigma0), sigma1, sigma_mpiv) * np.log(10.0)
            else:
                sigma_nat = sigma
            sampled = rng.lognormal(mean=np.log(f_st_center), sigma=sigma_nat, size=halo_count)
        elif distribution == "normal":
            sampled = rng.normal(loc=f_st_center, scale=sigma, size=halo_count)
        elif distribution == "uniform":
            sampled = rng.uniform(low=f_st_min, high=f_st_max, size=halo_count)
        else:
            raise ValueError(
                f"Unknown f_st painting distribution {distribution!r}. "
                "Use 'lognormal', 'normal', or 'uniform'."
            )

        return np.clip(sampled, f_st_min, f_st_max)
    
    def _f_st_paint_bounds(self) -> tuple[float, float]:
        """Clipping range ``(f_st_min, f_st_max)`` applied to sampled f_st values."""
        source = self.parameters.source
        f_st_min = float(getattr(source, "f_st_paint_min", getattr(source, "f_st_grid_min", 0.01)))
        f_st_max = float(getattr(source, "f_st_paint_max", getattr(source, "f_st_grid_max", 1.0)))
        return f_st_min, f_st_max

    def _raise_if_f_st_outside_profile_coverage(self, f_st_grid) -> None:
        """Fail early when sampled f_st can fall outside the precomputed f_st grid.

        The f_st counterpart of :meth:`_raise_if_halos_outside_profile_coverage`. Sampled
        values are clipped to ``[f_st_paint_min, f_st_paint_max]``, so that range must lie
        inside the grid; otherwise ``_nearest_f_st_indices`` would silently snap every
        out-of-range sample onto a grid end point.
        """
        f_st_grid = self._small_profile_array(f_st_grid)
        grid_min, grid_max = float(f_st_grid.min()), float(f_st_grid.max())
        f_st_min, f_st_max = self._f_st_paint_bounds()
        # Relative tolerance: the grid is logspace/linspace-built and read back from HDF5.
        rtol = 1e-9
        if f_st_min >= grid_min * (1 - rtol) and f_st_max <= grid_max * (1 + rtol):
            return
        raise RuntimeError(
            f"f_st painting range [{f_st_min:.6g}, {f_st_max:.6g}] (f_st_paint_min/max) lies "
            f"outside the precomputed f_st grid [{grid_min:.6g}, {grid_max:.6g}]. Samples "
            "outside the grid would be snapped onto its end points. Narrow "
            "f_st_paint_min/max, or widen f_st_grid_min/max and recompute the profiles."
        )

    def _nearest_f_st_indices(self, sampled_f_st: np.ndarray, f_st_grid: np.ndarray) -> np.ndarray:
        """Map sampled f_st values to the nearest precomputed f_st-grid index."""
        f_st_grid = self._small_profile_array(f_st_grid)
        return np.abs(np.log(sampled_f_st[:, None]) - np.log(f_st_grid[None, :])).argmin(axis=1)

    def _make_f_st_rng(self, z_index: int):
        # Seed by the raw snapshot number, not the loader index, so a given physical
        # snapshot always draws the same f_st sample regardless of which other
        # snapshots are available (finding 5). See _snapshot_key.
        seed = getattr(self.parameters.source, "f_st_paint_seed", None)
        if seed is None:
            return np.random.default_rng()
        return np.random.default_rng(int(seed) + self._snapshot_key(z_index))


    # ------------------------------------------------------------------------------------
    # Halo -> profile-bin assignment (legacy nearest bin | v2 log-M weight split)
    # ------------------------------------------------------------------------------------
    def _mass_interpolation_active(self) -> bool:
        return bool(getattr(self.parameters, "mass_interpolation_active", False))

    def _mass_interpolation_weights(self, masses: np.ndarray, edges: np.ndarray):
        """Log-M interpolation weights of ``masses`` between the bin centres of one alpha column.

        ``edges`` are this column's mass-bin edges at the painting redshift; the nodes are their
        geometric centres. A halo with c_j <= M < c_{j+1} gets (1 - w) on bin j and w on bin j+1,
        w = (log M - log c_j) / (log c_{j+1} - log c_j). Below the first and above the last node
        it is clamped to that node. Zero knot at M_min = ``source.halo_mass_min`` (the switch-on
        cutoff): when c_j <= M_min < M, the weight on j+1 is measured from M_min instead,
        w' = (log M - log M_min)/(log c_{j+1} - log M_min), and the remaining 1 - w' goes to bin j,
        whose profile is zero (its centre trajectory is below the cutoff), i.e. it paints nothing.
        For M_min < M < c_0 the weight w' goes to bin 0 and 1 - w' is dropped (reported as
        ``dropped``) -- the profile there tends continuously to zero at the cutoff.

        Returns ``(lower_bin, upper_bin, w_lower, w_upper, dropped)`` arrays.
        """
        lc = np.log10(np.sqrt(edges[:-1] * edges[1:]))
        lm = np.log10(masses)
        n = lc.size
        j = np.searchsorted(lc, lm, side="right") - 1
        lo = np.clip(j, 0, n - 1)
        hi = np.clip(j + 1, 0, n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(hi > lo, (lm - lc[lo]) / (lc[hi] - lc[lo]), 0.0)
        w = np.clip(w, 0.0, 1.0)
        dropped = np.zeros_like(lm)
        lmin = np.log10(float(self.parameters.source.halo_mass_min))
        # knot inside an interval: c_j <= M_min < M < c_{j+1}
        knot = (j >= 0) & (j < n - 1) & (lc[lo] <= lmin) & (lm > lmin)
        w = np.where(knot, np.clip((lm - lmin) / (lc[hi] - lmin), 0.0, 1.0), w)
        # below the first node, with the cutoff below it too: M_min < M < c_0
        first = (j < 0) & (lmin < lc[0]) & (lm > lmin)
        w_first = np.clip((lm - lmin) / (lc[0] - lmin), 0.0, 1.0)
        w_lower = np.where(first, w_first, 1.0 - w)
        w_upper = np.where(first, 0.0, w)
        dropped = np.where(first, 1.0 - w_first, 0.0)
        return lo, hi, w_lower, w_upper, dropped

    def _iter_bin_assignments(self, halo_catalog, mass_range, alpha_indices, mass_indices, solver_cfg):
        """Yield ``(alpha_index, mass_index, bin_catalog, count, members)`` for every profile bin
        with halos; ``members`` are the halos' indices in ``halo_catalog``.

        Legacy / ``mass_interpolation='none'``: the halos inside the bin (nearest-bin painting,
        bit-identical to the previous loop), count = number of halos. v2 ``'log_linear'``: every
        halo is split between its two neighbouring mass nodes (see
        :meth:`_mass_interpolation_weights`); the bin catalog carries the weights and count is
        their sum. Weight dropped at the cutoff knot is accumulated in ``self._knot_dropped_weight``.
        """
        self._knot_dropped_weight = 0.0
        alpha_edges = solver_cfg.halo_mass_accretion_alpha
        if not self._mass_interpolation_active():
            for alpha_index in alpha_indices:
                loop_alpha_range = [alpha_edges[alpha_index], alpha_edges[alpha_index + 1]]
                for mass_index in mass_indices:
                    loop_mass_range = [mass_range[mass_index, alpha_index], mass_range[mass_index + 1, alpha_index]]
                    halo_indices = halo_catalog.get_halo_indices(loop_alpha_range, loop_mass_range)
                    if halo_indices.size == 0:
                        continue
                    yield alpha_index, mass_index, halo_catalog.at_indices(halo_indices), halo_indices.size, halo_indices
            return

        a_idx = np.searchsorted(np.asarray(alpha_edges), halo_catalog.alphas, side="right") - 1
        for alpha_index in alpha_indices:
            sel = np.where(a_idx == alpha_index)[0]
            if sel.size == 0:
                continue
            lo, hi, w_lo, w_hi, dropped = self._mass_interpolation_weights(
                halo_catalog.masses[sel], np.asarray(mass_range[:, alpha_index]))
            self._knot_dropped_weight += float(dropped.sum())
            bins = np.concatenate([lo, hi])
            weights = np.concatenate([w_lo, w_hi])
            members = np.concatenate([sel, sel])
            keep = weights > 0
            bins, weights, members = bins[keep], weights[keep], members[keep]
            for mass_index in np.unique(bins):
                m = bins == mass_index
                bin_catalog = halo_catalog.at_indices(members[m])
                bin_catalog.weights = weights[m]
                yield alpha_index, int(mass_index), bin_catalog, float(weights[m].sum()), members[m]

    @staticmethod
    def _bh_node_weights(bh_masses: np.ndarray, nodes: np.ndarray):
        """Split every BH between its two neighbouring BH-mass nodes, linearly in M_BH.

        Returns ``(lo, w_lo, w_hi)``: node ``lo`` gets weight ``w_lo`` and node ``lo + 1`` gets
        ``w_hi`` (``w_lo + w_hi = 1``). Linear in M (not log M) is exact when the heating profile
        scales linearly with the BH mass.
        """
        if nodes.size == 1:
            zeros = np.zeros(bh_masses.size, dtype=int)
            return zeros, np.ones(bh_masses.size), np.zeros(bh_masses.size)
        lo = np.clip(np.searchsorted(nodes, bh_masses, side="right") - 1, 0, nodes.size - 2)
        w_hi = (bh_masses - nodes[lo]) / (nodes[lo + 1] - nodes[lo])
        w_hi = np.clip(w_hi, 0.0, 1.0)      # only rounding at the grid ends; real outliers are rejected before
        return lo, 1.0 - w_hi, w_hi

    def _paint_black_holes(self, halo_catalog: HaloCatalog, profiles, profile_z_index: int, z: float,
                           fft_backend: str, fft_workers: int):
        """Fourier-space temperature contribution of the central black holes, or ``None``.

        Every halo with ``bh_masses > 0`` is split between the two neighbouring nodes of
        ``profiles.M_BH_grid`` (:meth:`_bh_node_weights`), and each node is painted once with its
        heating profile ``rho_heat_BH[:, node, z]``, exactly like a stellar mass bin. Returns
        ``None`` when there is nothing to paint (no BH masses on the catalog, no BH profiles, or
        no halo with a BH), so runs without black holes are unchanged.
        """
        if getattr(halo_catalog, "bh_lx_history", None) is not None:
            return self._paint_black_hole_histories(halo_catalog, profiles, profile_z_index, z,
                                                    fft_backend, fft_workers)
        bh_masses = getattr(halo_catalog, "bh_masses", None)
        if bh_masses is None or getattr(profiles, "rho_heat_BH", None) is None:
            if bh_masses is not None and np.any(bh_masses > 0):
                self.logger.warning(
                    "The halo catalog has black holes but the radiation profiles have no BH "
                    "heating profiles (rho_heat_BH is None): BH heating is NOT painted. "
                    "Recompute the profiles with force_recompute=True.")
            return None

        nodes = np.asarray(profiles.M_BH_grid, dtype=float)
        members = np.flatnonzero(bh_masses > 0)
        if members.size == 0:
            return None
        m = bh_masses[members]
        tol = 1e-6
        outside = (m < nodes[0] * (1 - tol)) | (m > nodes[-1] * (1 + tol))
        if np.any(outside):
            raise ValueError(
                f"{int(outside.sum())} black hole(s) at z={z:.2f} lie outside the BH profile grid "
                f"[{nodes[0]:.3e}, {nodes[-1]:.3e}] Msun/h (BH masses span [{m.min():.3e}, {m.max():.3e}]). "
                "Adjust source.M_seed / source.M_BH_max and recompute the profiles (force_recompute=True).")

        lo, w_lo, w_hi = self._bh_node_weights(m, nodes)
        node_of = np.concatenate([lo, lo + 1])
        weight_of = np.concatenate([w_lo, w_hi])
        member_of = np.concatenate([members, members])
        keep = weight_of > 0
        node_of, weight_of, member_of = node_of[keep], weight_of[keep], member_of[keep]

        nGrid = self.parameters.simulation.Ncell
        LBox = self.parameters.simulation.Lbox
        radial_grid = np.asarray(profiles.r_grid_cell[:]) / (1 + z)        # pMpc/h, as for the halos
        fa_total = None
        for node in np.unique(node_of):
            sel = node_of == node
            Temp_profile = profiles.profile_of_BH_bin(profile_z_index, int(node))
            assert np.all(np.isfinite(Temp_profile)), f"rho_heat_BH[:, {node}, {profile_z_index}] is malformed"
            kernel = stacked_T_kernel(
                radial_grid * (1 + z), Temp_profile, LBox, nGrid,
                nGrid_min=self.parameters.simulation.minimum_grid_size_heat,
            )
            if not np.any(kernel > 0) or (kmean := _checked_kernel_mean(kernel)) <= 0:
                continue
            node_catalog = halo_catalog.at_indices(member_of[sel])
            node_catalog.weights = weight_of[sel]
            fa_halo = precompute_fft(node_catalog.to_mesh(), backend=fft_backend, workers=fft_workers)
            renorm = (
                _trapz(Temp_profile * 4 * np.pi * radial_grid ** 2, radial_grid)
                / (LBox / (1 + z)) ** 3 / kmean
            )
            fa = fourier_multiply_kernel(fa_halo, kernel, backend=fft_backend, workers=fft_workers) * renorm
            fa_total = fa if fa_total is None else fa_total + fa

        self.logger.info(f"Painted {members.size} black hole(s) on {np.unique(node_of).size} BH-mass node(s) at z={z:.2f}.")
        return fa_total

    def _paint_black_hole_histories(self, halo_catalog: HaloCatalog, profiles, profile_z_index: int, z: float,
                                    fft_backend: str, fft_workers: int):
        """History-based BH heating: sum over emission nodes j of L_j(halo) x K_j(r, z).

        ``halo_catalog.bh_lx_history[h, j]`` is the soft L_X [erg/s] emitted around emission node
        j by all BHs that end up in halo h; ``profiles.rho_heat_BH[:, j, z]`` is the heating per
        erg/s emitted around node j (``profiles.BH_emission_z``). Each node is painted once, with
        the halos weighted by their luminosity at that node.
        """
        L = np.asarray(halo_catalog.bh_lx_history, dtype=np.float64)
        nodes_z = getattr(profiles, "BH_emission_z", None)
        if getattr(profiles, "rho_heat_BH", None) is None or nodes_z is None:
            if np.any(L > 0):
                raise ValueError(
                    "The halo catalog carries BH luminosity histories but the radiation profiles "
                    "are not history-based (BH_emission_z is None). Set "
                    "parameters.source.BH_emission_redshifts and recompute the profiles.")
            return None
        nodes_z = np.asarray(nodes_z[...], dtype=float)
        if L.shape[1] != nodes_z.size:
            raise ValueError(f"bh_lx_history has {L.shape[1]} emission nodes, the profiles {nodes_z.size}.")
        if not np.allclose(np.sort(nodes_z)[::-1],
                           np.sort(np.asarray(self.parameters.source.BH_emission_redshifts, float))[::-1],
                           rtol=0, atol=1e-6):
            raise ValueError("source.BH_emission_redshifts differ from the redshifts the BH profiles "
                             "were computed for; recompute the profiles.")
        if z < nodes_z.min() - 1e-6:
            self.logger.warning(f"Painting at z={z:.3f}, below the last BH emission node z={nodes_z.min():.3f}: "
                                "BH emission after that node is missing.")

        nGrid = self.parameters.simulation.Ncell
        LBox = self.parameters.simulation.Lbox
        radial_grid = np.asarray(profiles.r_grid_cell[:]) / (1 + z)        # pMpc/h, as for the halos
        fa_total = None
        used = 0
        for j in np.flatnonzero(L.sum(axis=0) > 0):
            Temp_profile = np.asarray(profiles.rho_heat_BH[:, j, profile_z_index], dtype=float)
            assert np.all(np.isfinite(Temp_profile)), f"rho_heat_BH[:, {j}, {profile_z_index}] is malformed"
            kernel = stacked_T_kernel(
                radial_grid * (1 + z), Temp_profile, LBox, nGrid,
                nGrid_min=self.parameters.simulation.minimum_grid_size_heat,
            )
            if not np.any(kernel > 0) or (kmean := _checked_kernel_mean(kernel)) <= 0:
                continue                         # e.g. a node after the observed redshift
            members = np.flatnonzero(L[:, j] > 0)
            # to_mesh stores weights as float32 (max ~3e38), so paint L / L_ref and scale back:
            # soft L_X of a single AGN is easily 1e40-1e44 erg/s.
            L_ref = float(L[members, j].max())
            node_catalog = halo_catalog.at_indices(members)
            node_catalog.weights = L[members, j] / L_ref
            fa_halo = precompute_fft(node_catalog.to_mesh(), backend=fft_backend, workers=fft_workers)
            renorm = (
                _trapz(Temp_profile * 4 * np.pi * radial_grid ** 2, radial_grid)
                / (LBox / (1 + z)) ** 3 / kmean
            ) * L_ref
            fa = fourier_multiply_kernel(fa_halo, kernel, backend=fft_backend, workers=fft_workers) * renorm
            fa_total = fa if fa_total is None else fa_total + fa
            used += 1

        n_bh_halos = int(np.count_nonzero(L.sum(axis=1)))
        self.logger.info(f"Painted the BH luminosity histories of {n_bh_halos} halo(s) "
                         f"on {used} emission node(s) at z={z:.2f}.")
        return fa_total

    def paint_single_mass_bin(
        self,
        halo_catalog: HaloCatalog,
        z: float,
        radial_grid: np.ndarray,
        r_lyal: np.ndarray,
        profiles_of_bin: tuple[np.ndarray, np.ndarray, np.ndarray],
        store_grids: list | tuple = ('delta_b', 'Grid_Temp', 'Grid_xHII', 'Grid_xal'),
    ):
        """Paint one mass/alpha bin and return **Fourier-space** contributions.

        By returning Fourier-space arrays instead of real-space grids, the
        coordinator can accumulate contributions from all bins in Fourier space
        and perform exactly **3 inverse FFTs** per snapshot — regardless of how
        many mass bins there are.  For 200 bins this reduces 600 inverse FFTs to
        3, an O(N_bins) algorithmic saving.

        GPU backends (jax, torch) keep all data on-device throughout; the
        coordinator does a single device→CPU transfer at the final IFFT step.

        Args:
            halo_catalog (HaloCatalog): Subset of halos for this bin.
            z (float): Snapshot redshift.
            radial_grid (np.ndarray): Radial coordinate grid for profiles.
            r_lyal (np.ndarray): Radial grid for Lyman-alpha profiles.
            profiles_of_bin (tuple): ``(R_bubble, rho_alpha, Temp_profile)``.
            store_grids (sequence): Field names to compute (others yield None).

        Returns:
            tuple: ``(fa_xHII, fa_lyal, fa_temp)`` — Fourier-space contributions
            on the appropriate device, or None for skipped fields.
        """
        cores = self.parameters.simulation.cores
        fft_backend = _resolve_fft_backend(self.parameters.simulation.fft_backend)
        # Bounded by this rank's allocated CPUs, like the final inverse FFTs. The old
        # workers=-1 for cores <= 1 used every node CPU in every per-bin FFT, an N-fold
        # oversubscription under N ranks per node (review_2026-09-14 finding 3). Computed here
        # rather than passed in because this method also runs inside ProcessPoolExecutor workers.
        fft_workers = _fft_worker_count(fft_backend in _GPU_BACKENDS, cores)

        nGrid = self.parameters.simulation.Ncell
        LBox = self.parameters.simulation.Lbox
        truncate = False
        R_bubble, rho_alpha_, Temp_profile = profiles_of_bin

        halo_grid = halo_catalog.to_mesh()
        fa_halo = precompute_fft(halo_grid, backend=fft_backend, workers=fft_workers)

        fa_xHII = None
        if "Grid_xHII" in store_grids:
            x_HII_profile = np.zeros(len(radial_grid))
            x_HII_profile[radial_grid < R_bubble / (1 + z)] = 1
            profile_fn = interp1d(radial_grid * (1 + z), x_HII_profile, bounds_error=False, fill_value=(1, 0))
            kernel = profile_to_3Dkernel(profile_fn, nGrid, LBox)
            # fill_value=(1, 0) makes the origin cell read 1, so the kernel always has a positive
            # cell and a bubble smaller than one cell is painted through that cell with this same
            # renorm. The former sub-cell branch (`elif not np.any(kernel > 0)`) could never run
            # and is removed (review_2026-09-14 finding 2).
            kmean = _checked_kernel_mean(kernel)
            if kmean > 0:
                renorm = (
                    _trapz(x_HII_profile * 4 * np.pi * radial_grid ** 2, radial_grid)
                    / (LBox / (1 + z)) ** 3 / kmean
                )
                fa_xHII = fourier_multiply_kernel(fa_halo, kernel, backend=fft_backend, workers=fft_workers) * renorm

        fa_lyal = None
        if "Grid_xal" in store_grids:
            x_alpha_prof = 1.81e11 * rho_alpha_ / (1 + z)
            if isinstance(truncate, float):
                x_alpha_prof[r_lyal * (1 + z) < truncate] = x_alpha_prof[r_lyal * (1 + z) < truncate][-1]
            kernel = stacked_lyal_kernel(
                r_lyal * (1 + z), x_alpha_prof, LBox, nGrid,
                nGrid_min=self.parameters.simulation.minimum_grid_size_lyal,
            )
            if np.any(kernel > 0) and (kmean := _checked_kernel_mean(kernel)) > 0:
                renorm = (
                    _trapz(x_alpha_prof * 4 * np.pi * r_lyal ** 2, r_lyal)
                    / (LBox / (1 + z)) ** 3 / kmean
                )
                fa_lyal = fourier_multiply_kernel(fa_halo, kernel, backend=fft_backend, workers=fft_workers) * renorm

        fa_temp = None
        if "Grid_Temp" in store_grids:
            if isinstance(truncate, float):
                Temp_profile[radial_grid * (1 + z) < truncate] = Temp_profile[radial_grid * (1 + z) < truncate][-1]
            kernel = stacked_T_kernel(
                radial_grid * (1 + z), Temp_profile, LBox, nGrid,
                nGrid_min=self.parameters.simulation.minimum_grid_size_heat,
            )
            if np.any(kernel > 0) and (kmean := _checked_kernel_mean(kernel)) > 0:
                renorm = (
                    _trapz(Temp_profile * 4 * np.pi * radial_grid ** 2, radial_grid)
                    / (LBox / (1 + z)) ** 3 / kmean
                )
                fa_temp = fourier_multiply_kernel(fa_halo, kernel, backend=fft_backend, workers=fft_workers) * renorm

        return fa_xHII, fa_lyal, fa_temp
