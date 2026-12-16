"""Generic base loader for N-body simulations with merger tree support.

Provides :class:`MergerTreeLoader`, an abstract mid-level class that sits
between :class:`~beorn.load_input_data.base.BaseLoader` and concrete
simulation-specific loaders (e.g.
:class:`~beorn.load_input_data.cosmo_sim_thesan.ThesanLoader`).

Responsibilities handled here so subclasses do not have to repeat them:

- **Main-progenitor branch walking** — given a cached flat tree, walks
  each halo's main progenitor branch over the requested lookback window.
- **Vectorised alpha fitting** — calls
  :func:`~beorn.load_input_data.alpha_fitting.vectorized_alpha_fit` on the
  assembled mass histories to derive per-halo accretion rates.
- **Fallback alpha** — halos not present in the tree, or whose history is
  too short to fit reliably, receive a fallback value controlled by
  ``parameters.source.alpha_fallback``.
- **Early snapshots** — the first ``mass_accretion_lookback - 1`` snapshots of a
  simulation have no branch long enough to fit at all.  Each of their halos
  inherits the alpha fitted for its descendant at the nearest later snapshot
  whose window covers it, rather than a single hardcoded constant for the box.
- **Alpha range clamping** — per-halo alphas are clipped to the paintable
  range ``[solver.halo_mass_accretion_alpha[0],
  solver.halo_mass_accretion_alpha[-2]]`` so every halo maps to a valid
  profile bin.
- **HaloCatalog assembly** — merges tree-derived alphas with positions and
  masses from the group/FoF catalog returned by the subclass.
"""
from __future__ import annotations

import hashlib
import logging
from abc import abstractmethod
import numpy as np

from .base import BaseLoader
from .alpha_fitting import vectorized_alpha_fit
from ..structs import HaloCatalog, Parameters

logger = logging.getLogger(__name__)


class MergerTreeLoader(BaseLoader):
    """Abstract base loader for simulations with merger trees.

    Subclass this and implement :meth:`load_tree_cache`,
    :meth:`get_halo_information_from_catalog`, and :meth:`load_density_field`.
    Optionally override :meth:`load_rsd_fields` if velocity data is available.
    The higher-level
    :meth:`load_halo_catalog` is implemented here and calls those methods
    automatically.

    The tree cache is a flat HDF5 file containing four or five parallel arrays
    that describe every entry across all snapshots:

    - ``tree_halo_ids``      — subhalo index within its snapshot
    - ``tree_snap_num``      — snapshot index
    - ``tree_mass``          — halo mass (simulation units; conversion is
      done by the subclass in
      :meth:`get_halo_information_from_catalog`)
    - ``tree_main_progenitor`` — index into these arrays pointing to the
      main progenitor entry (one snapshot earlier), or -1 if none
    - ``tree_is_central``    — (optional) bool flag; True for FoF centrals.
      When present, satellite halos are excluded from alpha fitting.

    This minimal schema is simulation-agnostic.  It can be produced from
    LHaloTree (IllustrisTNG / THESAN), Consistent-Trees, SubFind, or any
    other format by writing an extraction notebook that reads the native
    format and writes this simplified cache.

    Args:
        parameters (Parameters): BEoRN parameter container.
    """

    def __init__(self, parameters: Parameters):
        super().__init__(parameters)
        # Whether the tree cache last read supplied a central mask.  Set in
        # get_halo_accretion_rate_from_tree, consumed by load_halo_catalog.
        self._tree_cache_is_central_filtered = False
        # Alphas inherited by each early snapshot, keyed by raw snapshot number, so a
        # repeated load does not redo the walks.  See _inherit_alphas_from_descendants.
        self._inherited_alpha_cache = {}

        # Optional per-tree-entry black-hole masses [Msun], aligned with the tree cache arrays
        # and computed outside the loader (e.g. black_holes.evolve_black_holes_on_tree). When
        # set, load_halo_catalog maps them onto the FoF groups as HaloCatalog.bh_masses.
        self.bh_tree_masses = None
        # History-based BH painting (parameters.source.BH_emission_redshifts set): soft X-ray
        # luminosity [erg/s] of every tree entry, computed outside the loader (e.g.
        # BH_xray_luminosity(bh_tree_masses, parameters)). load_halo_catalog sums it over all
        # progenitors of each group at every emission node -> HaloCatalog.bh_lx_history.
        self.bh_tree_luminosity = None
        self._bh_history_cache = None          # (descendant, snapshot order) of the tree

    # ── Abstract interface ─────────────────────────────────────────────────

    @abstractmethod
    def load_tree_cache(self):
        """Load the simplified merger tree cache from disk.

        Returns:
            tuple of four or five 1D arrays, all with the same length:

            - ``tree_halo_ids``        (int): subhalo index within snapshot
            - ``tree_snap_num``        (int): snapshot index
            - ``tree_mass``            (float): halo mass (raw simulation units)
            - ``tree_main_progenitor`` (int): array index of main progenitor,
              or -1 when there is no progenitor
            - ``tree_is_central``      (bool, optional): True for FoF central
              subhalos.  When present, satellite subhalos are excluded from
              alpha fitting (satellites undergo tidal stripping, producing
              decreasing mass histories and unreliable alpha fits).
        """

    @abstractmethod
    def get_halo_information_from_catalog(
        self, redshift_index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load positions, masses, and the subhalo→group mapping for one snapshot.

        Args:
            redshift_index (int): Index into :attr:`redshifts`.

        Returns:
            tuple of three arrays:

            - ``positions``              (N, 3) float — comoving positions in Mpc/h
            - ``masses``                 (N,)   float — halo masses in M☉/h
            - ``subhalo_to_group_map``   (S,)   int   — for each subhalo entry
              in the tree, the group/FoF index it belongs to (length S ≥ N)
        """

    def load_rsd_fields(self, redshift_index: int):
        """RSD velocity fields — not required for basic post-processing.

        Override in a subclass if particle velocity data is available and
        you want redshift-space-distortion corrections to the 21cm signal.

        Raises:
            NotImplementedError: Always, unless overridden.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not provide RSD fields. "
            "Override load_rsd_fields() in a subclass if velocity data is available."
        )

    @property
    def catalogs(self) -> list:
        """Sentinel list used by PaintingCoordinator to identify halo-bearing snapshots.

        Every snapshot in a merger-tree loader has a halo catalog, so all
        entries are non-None.  The list length equals ``self.redshifts.size``.
        """
        return [True] * self.redshifts.size

    @property
    def snapshot_numbers(self) -> np.ndarray:
        """Raw simulation snapshot number backing each entry of :attr:`redshifts`.

        ``redshifts`` may be a filtered subset of the simulation's snapshots (by
        redshift range, or by which data products are on disk), so a position in
        that array is **not** interchangeable with the snapshot number stored in
        the tree cache's ``tree_snap_num``.  Anything that cross-references the two
        must translate through this property.

        The default assumes the identity mapping, which is correct for loaders that
        expose every snapshot.  Subclasses that filter must override it.
        """
        return np.arange(self.redshifts.size)

    @property
    def all_snapshot_redshifts(self) -> np.ndarray:
        """Redshift of *every* simulation snapshot, indexed by raw snapshot number.

        Unlike :attr:`redshifts` this is not filtered, so it can be indexed directly
        with ``tree_snap_num`` values.  Progenitor branches step through consecutive
        simulation snapshots regardless of which ones the loader exposes, so fitting
        an accretion rate needs the unfiltered redshifts.

        The default returns :attr:`redshifts`, correct only when
        :attr:`snapshot_numbers` is the identity.  Subclasses that filter must override.
        """
        return np.asarray(self.redshifts)

    @property
    def input_tag(self) -> str:
        """Short identifier for this dataset, used to namespace output files.

        Derived from the simulation code name and the Ncell/Lbox grid settings.
        Subclasses may override to include a path-based hash if multiple
        simulations with the same code name are used simultaneously.
        """
        sim = self.parameters.simulation
        code = getattr(self, "simulation_code", "mergertree")
        h = hashlib.md5(code.encode()).hexdigest()[:8]
        return f"{code.lower().replace('-', '_')}_N{sim.Ncell}_L{int(sim.Lbox)}_{h}"

    # ── Concrete HaloCatalog assembly ─────────────────────────────────────

    def load_halo_catalog(self, redshift_index: int) -> HaloCatalog:
        """Load halo catalog with per-halo accretion rates from the merger tree.

        Halos that are not represented in the tree, or whose mass history is
        too short to fit, receive the fallback alpha value (see
        :meth:`fallback_alpha`).  All alphas are clipped to the paintable
        range defined by ``solver.halo_mass_accretion_alpha``.

        When ``source.alpha_constant`` (or ``source.alpha_constant_z``) is set the merger
        tree is bypassed entirely: every halo receives that value and no tree data is read.

        Args:
            redshift_index (int): Index into :attr:`redshifts`.

        Returns:
            HaloCatalog: Catalog with positions, masses, and per-halo alphas.
        """
        alpha_constant = getattr(self.parameters.source, "alpha_constant", None)
        alpha_constant_z = getattr(self.parameters.source, "alpha_constant_z", None)
        alpha_source = "source.alpha_constant"
        if alpha_constant is None and alpha_constant_z is not None:
            alpha_source = "source.alpha_constant_z (interpolated at this snapshot)"
            z_table, alpha_table = alpha_constant_z[0], alpha_constant_z[1]
            alpha_constant = float(
                np.interp(self.redshifts[redshift_index], z_table, alpha_table)
            )

        if alpha_constant is not None:
            # Constant-alpha mode: skip the tree read and the progenitor walk.
            positions, masses, _ = self.get_halo_information_from_catalog(redshift_index)
            full_alphas = np.full(masses.size, float(alpha_constant))
        else:
            # 1. Fit alpha from merger tree for halos that appear in it
            tree_halo_ids, halo_alphas = self.get_halo_accretion_rate_from_tree(redshift_index)
            # Halos whose branch is shorter than the lookback window come back as NaN
            # (step 4 turns them into alpha_fb).  They must not poison the mean/median
            # that defines alpha_fb itself, so derive it from the well-fitted halos only.
            alpha_fb = self.fallback_alpha(halo_alphas[np.isfinite(halo_alphas)])

            # 2. Load positions/masses from the group catalog
            positions, masses, subhalo_to_group_map = self.get_halo_information_from_catalog(redshift_index)
            n_groups = masses.size

            # 3. Map tree-derived alphas onto the full group array.
            #
            # The tree is indexed by subhalo, the catalog by FoF group, so this step is a
            # projection.  When the cache carries a central mask the roots are already
            # filtered to FoF centrals, and the projection must be injective: exactly one
            # alpha per group.  Without the mask several subhalos of one group land on the
            # same row and NumPy's last-write-wins hands the row to the highest
            # SubhaloNumber — the least-bound satellite, whose stripped history fits an
            # alpha near zero.  See fst_stochastic/docs/central_satellite.md.
            #
            # The flag is set by get_halo_accretion_rate_from_tree above, so the (large,
            # possibly un-memoized) cache is not read a second time here.
            central_filtered = self._tree_cache_is_central_filtered
            full_alphas = np.full(n_groups, alpha_fb)
            if tree_halo_ids.size > 0:
                # Bounds-check before indexing: an out-of-range SubhaloNumber would either
                # raise or silently wrap onto an unrelated group.
                in_range = (tree_halo_ids >= 0) & (tree_halo_ids < subhalo_to_group_map.size)
                n_invalid = int((~in_range).sum())
                if n_invalid:
                    logger.warning(
                        f"z-index {redshift_index}: {n_invalid} of {tree_halo_ids.size} tree "
                        f"halo ids fall outside subhalo_to_group_map (size "
                        f"{subhalo_to_group_map.size}) and are dropped."
                    )
                ids = tree_halo_ids[in_range]
                alphas = halo_alphas[in_range]

                group_ids = subhalo_to_group_map[ids]
                valid = (group_ids >= 0) & (group_ids < n_groups)
                target_groups = group_ids[valid]

                # Uniqueness of the target rows is the invariant that makes this a
                # projection rather than a race.
                unique_targets, counts = np.unique(target_groups, return_counts=True)
                n_duplicate = int((counts > 1).sum())
                if n_duplicate:
                    message = (
                        f"z-index {redshift_index}: {n_duplicate} FoF groups receive more than "
                        f"one tree-derived alpha ({target_groups.size} assignments onto "
                        f"{unique_targets.size} groups). The surviving value is then decided "
                        f"by array-assignment order, not by physics."
                    )
                    if central_filtered:
                        raise ValueError(
                            f"{message} The cache supplies a central mask, so the roots should "
                            "already be one per FoF group; a duplicate means the mask and the "
                            "group catalog disagree."
                        )
                    logger.warning(message)

                full_alphas[target_groups] = alphas[valid]
                logger.debug(
                    f"z-index {redshift_index}: {tree_halo_ids.size} tree roots "
                    f"({'central-filtered' if central_filtered else 'all subhalos'}), "
                    f"{n_invalid} out of range, {target_groups.size} valid mappings onto "
                    f"{unique_targets.size} groups, {n_groups - unique_targets.size} groups "
                    f"left at the fallback alpha {alpha_fb:.4f}."
                )

            # 4. Replace non-finite values (inf/nan from short/missing histories)
            full_alphas[~np.isfinite(full_alphas)] = alpha_fb

        # 5. Clamp to the paintable alpha range
        alpha_range = self.parameters.solver.halo_mass_accretion_alpha
        if alpha_constant is not None:
            # Nothing to clamp — but a value outside the grid would silently paint
            # every halo with the wrong profile bin, so fail loudly instead.
            if not (alpha_range[0] <= alpha_constant < alpha_range[-1]):
                raise ValueError(
                    f"{alpha_source}={alpha_constant} lies outside the paintable "
                    f"alpha grid solver.halo_mass_accretion_alpha="
                    f"[{alpha_range[0]}, {alpha_range[-1]}]."
                )
        else:
            below = full_alphas < alpha_range[0]
            above = full_alphas > alpha_range[-2]
            full_alphas[below] = alpha_range[0]
            full_alphas[above] = alpha_range[-2]
            logger.debug(
                f"z-index {redshift_index}: clamped {below.sum()} alphas below "
                f"{alpha_range[0]:.2f} and {above.sum()} above {alpha_range[-2]:.2f}"
            )

        # 6. Black holes: map the externally computed per-tree-entry masses onto the groups.
        bh_masses = None
        if getattr(self, "bh_tree_masses", None) is not None:
            bh_masses = self.tree_values_on_groups(
                redshift_index, self.bh_tree_masses, subhalo_to_group_map, masses.size)

        # 7. History-based BHs: luminosity history of all progenitors of each group.
        bh_lx_history = None
        if getattr(self, "bh_tree_luminosity", None) is not None:
            bh_lx_history = self.bh_luminosity_history_on_groups(
                redshift_index, subhalo_to_group_map, masses.size)

        catalog = HaloCatalog(
            positions=positions,
            masses=masses,
            alphas=full_alphas,
            parameters=self.parameters,
            redshift_index=redshift_index,
            redshift=float(self.redshifts[redshift_index]),
            bh_masses=bh_masses,
            bh_lx_history=bh_lx_history,
        )
        logger.debug(
            f"Catalog z={catalog.redshift:.3f}: "
            f"α min={full_alphas.min():.2f}  max={full_alphas.max():.2f}  "
            f"mean={full_alphas.mean():.2f}  std={full_alphas.std():.2f}"
        )
        return catalog

    # ── Tree walking and alpha fitting ────────────────────────────────────

    def get_halo_accretion_rate_from_tree(
        self, redshift_index: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Walk main progenitor branches and fit alpha for each halo.

        Halos not represented in the tree are omitted from the returned arrays;
        the caller fills the remainder with the fallback value.

        ``parameters.source.mass_accretion_lookback`` counts **simulation
        snapshots along the branch**, not entries of :attr:`redshifts`.  A branch
        steps through consecutive snapshots whether or not the loader exposes
        them, so the window — and hence the fitted alpha — does not change when
        the loader's snapshot list is filtered.  Halos whose branch ends before
        the window is full first inherit their alpha from a descendant branch (via
        :meth:`_inherit_alphas_from_descendants`), and only halos with no surviving
        descendant fall through to :meth:`fallback_alpha` in :meth:`load_halo_catalog`.
        This applies at every snapshot -- including the earliest, where no branch has a
        full window at all (``snap_now + 1 < lookback``) so every alpha is inherited
        (finding 4).

        Args:
            redshift_index (int): Index into :attr:`redshifts`.

        Returns:
            tuple:
            - ``halo_ids``  (K,) int   — subhalo indices for fitted halos
            - ``alphas``    (K,) float — fitted alpha, ``NaN`` where the branch
              was too short to fit
        """
        lookback = self.parameters.source.mass_accretion_lookback
        # tree_snap_num holds raw simulation snapshot numbers; redshift_index is a
        # position in the (possibly filtered) redshifts array.  Translate before
        # comparing the two -- they coincide only when no filtering happened.
        snap_now = int(self.snapshot_numbers[redshift_index])
        snapshot_redshifts = np.asarray(self.all_snapshot_redshifts)

        cache = self.load_tree_cache()
        if len(cache) == 5:
            tree_halo_ids, tree_snap_num, tree_mass, tree_main_progenitor, tree_is_central = cache
        else:
            tree_halo_ids, tree_snap_num, tree_mass, tree_main_progenitor = cache
            tree_is_central = None
        # Remembered for load_halo_catalog, which needs to know whether the roots are one
        # per FoF group (central mask present) or many (legacy four-array cache).
        self._tree_cache_is_central_filtered = tree_is_central is not None

        current_mask = (tree_snap_num == snap_now) & (tree_mass > 0)
        if tree_is_central is not None:
            current_mask &= tree_is_central
        current_halo_ids = tree_halo_ids[current_mask]
        n_halos = int(current_mask.sum())

        # 1. Fit alpha for branches at snap_now that fill the lookback window. An early
        #    snapshot (snap_now + 1 < lookback) cannot fill it -- the fit would be all-NaN
        #    -- so skip the walk there and seed all-NaN; step 2 supplies every alpha by
        #    inheritance (and its per-snapshot cache is then the only work on repeat calls).
        if snap_now + 1 < lookback:
            halo_alphas = np.full(n_halos, np.nan, dtype=np.float64)
        else:
            mass_history, snap_history, _ = self._walk_main_branches(
                np.flatnonzero(current_mask),
                lookback,
                tree_halo_ids,
                tree_snap_num,
                tree_mass,
                tree_main_progenitor,
            )
            halo_alphas = self._fit_branch_alphas(
                mass_history, snap_history, lookback, snapshot_redshifts
            )

        # 2. Short branches (NaN) inherit the alpha of the descendant branch they go on
        #    to follow -- at EVERY snapshot (fix_plan_2026-09-03 finding 4), not only the
        #    early ones. This removes the discontinuity where, at snap_now = lookback - 1,
        #    short branches switched abruptly from descendant inheritance to the single
        #    alpha_fallback constant (which collapsed the high-z alpha scatter: at z~14,
        #    ~98% of halos are short-branch). Halos with no surviving descendant keep NaN
        #    and fall through to alpha_fallback in load_halo_catalog.
        short = ~np.isfinite(halo_alphas)
        if short.any():
            halo_alphas = self._inherit_alphas_from_descendants(
                snap_now,
                current_halo_ids,
                halo_alphas,
                lookback,
                tree_halo_ids,
                tree_snap_num,
                tree_mass,
                tree_main_progenitor,
                tree_is_central,
            )

        n_short = int(np.isnan(halo_alphas).sum())
        logger.debug(
            f"Alpha at snapshot {snap_now}: {n_halos} halos, {n_short} still NaN after "
            f"fit+inherit (-> alpha_fallback), {int(np.isinf(halo_alphas).sum())} Inf values"
        )
        return current_halo_ids, halo_alphas

    def _walk_main_branches(
        self,
        root_rows: np.ndarray,
        lookback: int,
        tree_halo_ids: np.ndarray,
        tree_snap_num: np.ndarray,
        tree_mass: np.ndarray,
        tree_main_progenitor: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Walk the main progenitor branch of each root back over the window.

        Column 0 is the root itself, later columns step back in time.  A branch that
        terminates (or hits a non-positive mass) leaves the remaining columns empty:
        mass 0, snapshot -1, halo id -1.

        Args:
            root_rows (np.ndarray): Cache row indices of the roots to walk.
            lookback (int): Number of snapshots to walk, including the root.
            tree_halo_ids, tree_snap_num, tree_mass, tree_main_progenitor: the flat
                tree cache arrays (see :meth:`load_tree_cache`).

        Returns:
            tuple of three ``(n_roots, lookback)`` arrays: ``mass_history`` (float),
            ``snap_history`` (int) and ``id_history`` (int, the subhalo index of each
            branch entry).
        """
        n_roots = int(root_rows.size)
        mass_history = np.zeros((n_roots, lookback), dtype=np.float64)
        snap_history = np.full((n_roots, lookback), -1, dtype=np.int64)
        id_history = np.full((n_roots, lookback), -1, dtype=np.int64)

        pointer = np.asarray(root_rows)
        for step in range(lookback):
            alive = (pointer >= 0) & (pointer < tree_mass.size)
            if not alive.any():
                break
            # Clip the -1 terminators before indexing: a raw -1 would wrap around to
            # the last entry of the cache and splice an unrelated halo onto the branch.
            safe = np.where(alive, pointer, 0)
            mass = np.where(alive, tree_mass[safe], 0.0)
            # A non-positive mass ends the usable history: the fit works in log space.
            good = alive & (mass > 0)
            mass_history[:, step] = np.where(good, mass, 0.0)
            snap_history[:, step] = np.where(good, tree_snap_num[safe], -1)
            id_history[:, step] = np.where(good, tree_halo_ids[safe], -1)
            pointer = np.where(good, tree_main_progenitor[safe], -1)

        return mass_history, snap_history, id_history

    def _fit_branch_alphas(
        self,
        mass_history: np.ndarray,
        snap_history: np.ndarray,
        lookback: int,
        snapshot_redshifts: np.ndarray,
    ) -> np.ndarray:
        """Fit alpha for every branch that fills the window.

        Args:
            mass_history (np.ndarray): ``(n_roots, lookback)`` masses from
                :meth:`_walk_main_branches`.
            snap_history (np.ndarray): ``(n_roots, lookback)`` snapshot numbers, -1
                where the branch has ended.
            lookback (int): Window length a branch must reach to be fitted.
            snapshot_redshifts (np.ndarray): Redshift of every simulation snapshot,
                indexed by raw snapshot number.

        Returns:
            np.ndarray: ``(n_roots,)`` alphas, ``NaN`` where the branch was too short.
        """
        # Branches share only a handful of distinct snapshot patterns (main-progenitor
        # links occasionally skip a snapshot), so group identical patterns and fit each
        # group in one vectorised call against its own redshift vector.
        halo_alphas = np.full(snap_history.shape[0], np.nan, dtype=np.float64)
        lengths = (snap_history >= 0).sum(axis=1)
        fittable = lengths == lookback
        if fittable.any():
            rows_fittable = np.flatnonzero(fittable)
            patterns, inverse = np.unique(
                snap_history[rows_fittable], axis=0, return_inverse=True
            )
            inverse = inverse.ravel()
            # Bucket rows by pattern with one sort rather than rescanning `inverse`
            # per group, which would be O(n_groups * n_halos).
            order = np.argsort(inverse, kind="stable")
            starts = np.concatenate(
                [[0], np.cumsum(np.bincount(inverse, minlength=patterns.shape[0]))]
            )
            for group, pattern in enumerate(patterns):
                rows = rows_fittable[order[starts[group]:starts[group + 1]]]
                if rows.size == 0:
                    continue
                # Snapshot numbers decrease along a branch and snapshot_redshifts is
                # descending in the index, so this is ascending in z (now -> past),
                # which is what vectorized_alpha_fit requires.
                halo_alphas[rows] = vectorized_alpha_fit(
                    snapshot_redshifts[pattern], mass_history[rows]
                )

        return halo_alphas

    def _inherit_alphas_from_descendants(
        self,
        snap_now: int,
        current_halo_ids: np.ndarray,
        seed_alphas: np.ndarray,
        lookback: int,
        tree_halo_ids: np.ndarray,
        tree_snap_num: np.ndarray,
        tree_mass: np.ndarray,
        tree_main_progenitor: np.ndarray,
        tree_is_central: "np.ndarray | None",
    ) -> np.ndarray:
        """Fill short-branch (NaN) alphas from the descendant branch each halo follows.

        ``seed_alphas`` holds the per-halo fit for ``snap_now``: finite where the branch
        filled the lookback window, NaN where it was too short. This method leaves the
        finite entries untouched and supplies each NaN entry with the alpha fitted for a
        *descendant* -- a later reference snapshot is walked, and every branch passing
        through ``snap_now`` hands its alpha to the halo it occupies there. Applied at
        every snapshot (finding 4): for early snapshots the seed is all-NaN and this
        supplies every alpha; for later ones it fills only the recently-formed halos that
        the fit left NaN.

        The reference range is ``[max(snap_now + 1, lookback - 1), snap_now + lookback - 1]``:
        every such reference has a full window reaching ``snap_now``. For a general (non-
        early) snapshot that is ``[snap_now + 1, snap_now + lookback - 1]`` -- strictly
        later descendants. For an early snapshot it clamps to ``lookback - 1`` (the
        earliest snapshot that can fill a window at all), reproducing the original
        early-snapshot behaviour. References trade locality against coverage (a nearer one
        is more local but demands longer survival), so they are tried nearest-first and
        each only fills halos still uncovered: every halo gets the most local window
        available *to it*.
        Halos left over — no surviving descendant on any of these branches — keep ``NaN``
        and fall through to :meth:`fallback_alpha` in :meth:`load_halo_catalog`.

        The borrowed alpha is always fitted over a window later than (or straddling) the
        painted snapshot: it describes the branch the halo goes on to follow, not its own
        unmeasurable past.

        Args:
            snap_now (int): Raw snapshot number being painted.
            current_halo_ids (np.ndarray): Subhalo indices of the roots at ``snap_now``,
                in the order the returned alphas must follow.
            lookback (int): Window length in snapshots.
            tree_halo_ids, tree_snap_num, tree_mass, tree_main_progenitor,
                tree_is_central: the flat tree cache arrays.

        Returns:
            np.ndarray: ``(n_halos,)`` alphas, ``NaN`` where nothing could be inherited.
        """
        n_halos = int(current_halo_ids.size)
        cached = self._inherited_alpha_cache.get(snap_now)
        if cached is not None and cached.size == n_halos:
            return cached.copy()

        # Seed with the fit: finite entries (long branches) are kept as-is; only the NaN
        # (short-branch) entries are candidates for descendant inheritance below.
        inherited = np.array(seed_alphas, dtype=np.float64, copy=True)
        n_seed_finite = int(np.isfinite(inherited).sum())
        if n_halos == 0:
            self._inherited_alpha_cache[snap_now] = inherited
            return inherited.copy()

        snapshot_redshifts = np.asarray(self.all_snapshot_redshifts)
        last_snapshot = int(tree_snap_num.max())
        order = np.argsort(current_halo_ids)
        sorted_ids = current_halo_ids[order]
        contributions = {}

        reference_start = max(snap_now + 1, lookback - 1)
        for reference in range(reference_start, min(snap_now + lookback, last_snapshot + 1)):
            missing = ~np.isfinite(inherited)
            if not missing.any():
                break

            reference_mask = (tree_snap_num == reference) & (tree_mass > 0)
            if tree_is_central is not None:
                reference_mask &= tree_is_central
            if not reference_mask.any():
                continue

            mass_history, snap_history, id_history = self._walk_main_branches(
                np.flatnonzero(reference_mask),
                lookback,
                tree_halo_ids,
                tree_snap_num,
                tree_mass,
                tree_main_progenitor,
            )
            reference_alphas = self._fit_branch_alphas(
                mass_history, snap_history, lookback, snapshot_redshifts
            )

            # Match on the recorded snapshot number rather than the column index
            # `reference - snap_now`: main-progenitor links occasionally skip a snapshot,
            # so the column is not the snapshot offset.
            rows, columns = np.nonzero(snap_history == snap_now)
            progenitor_ids = id_history[rows, columns]
            progenitor_alphas = reference_alphas[rows]
            usable = np.isfinite(progenitor_alphas)
            progenitor_ids = progenitor_ids[usable]
            progenitor_alphas = progenitor_alphas[usable]
            if progenitor_ids.size == 0:
                continue

            # One halo cannot be the main progenitor of two branches; if the tree says
            # otherwise the surviving alpha would be decided by assignment order, the
            # same invariant load_halo_catalog enforces for the group projection.
            n_duplicate = progenitor_ids.size - np.unique(progenitor_ids).size
            if n_duplicate:
                logger.warning(
                    f"Snapshot {snap_now}: {n_duplicate} halos are claimed as the main "
                    f"progenitor of more than one branch at reference snapshot "
                    f"{reference}; the inherited alpha is then decided by "
                    "array-assignment order, not by physics."
                )

            position = np.searchsorted(sorted_ids, progenitor_ids)
            position = np.clip(position, 0, sorted_ids.size - 1)
            found = sorted_ids[position] == progenitor_ids
            targets = order[position[found]]
            # A nearer reference has already given these halos a more local window.
            fresh = missing[targets]
            inherited[targets[fresh]] = progenitor_alphas[found][fresh]
            # Count only entries filled by inheritance, excluding the seeded fit baseline.
            n_new = int(np.isfinite(inherited).sum()) - n_seed_finite - sum(contributions.values())
            if n_new:
                contributions[reference] = n_new

        n_inherited = int(np.isfinite(inherited).sum()) - n_seed_finite
        n_short = n_halos - n_seed_finite
        n_fallback = n_halos - int(np.isfinite(inherited).sum())
        logger.info(
            f"Snapshot {snap_now} (lookback {lookback}): {n_seed_finite}/{n_halos} halos "
            f"fitted directly, {n_short} short-branch of which {n_inherited} inherited alpha "
            f"from a descendant and {n_fallback} left to source.alpha_fallback. "
            f"Per reference snapshot (nearest first): {contributions}"
        )
        self._inherited_alpha_cache[snap_now] = inherited
        return inherited.copy()

    # ── Fallback alpha ────────────────────────────────────────────────────

    def fallback_alpha(self, fitted_alphas: np.ndarray) -> float:
        """Return the fallback alpha for halos not represented in the tree.

        Controlled by ``parameters.source.alpha_fallback``:

        - ``float``    — use that fixed value
        - ``"mean"``   — mean of ``fitted_alphas``
        - ``"median"`` — median of ``fitted_alphas``

        For ``"mean"`` / ``"median"`` with no fitted alpha at all (empty ``fitted_alphas``) the
        hardcoded last resort **0.6** is returned. That can still happen after short branches have
        inherited a descendant's alpha: a snapshot where no halo has a fittable history and none
        inherited one (typically the earliest, sparsest snapshots) falls back to 0.6 for every halo.

        Args:
            fitted_alphas (np.ndarray): Alphas already fitted from the tree
                (used when fallback is ``"mean"`` or ``"median"``).

        Returns:
            float: Fallback value.
        """
        fb = self.parameters.source.alpha_fallback
        if isinstance(fb, (int, float)):
            return float(fb)
        if fb == "mean":
            return float(np.mean(fitted_alphas)) if fitted_alphas.size else 0.6
        if fb == "median":
            return float(np.median(fitted_alphas)) if fitted_alphas.size else 0.6
        raise ValueError(
            f"parameters.source.alpha_fallback must be a float, 'mean', or 'median'; "
            f"got {fb!r}."
        )

    def bh_emission_snapshots(self) -> np.ndarray:
        """Snapshot numbers of ``parameters.source.BH_emission_redshifts`` (exact matches required)."""
        z_nodes = np.asarray(self.parameters.source.BH_emission_redshifts, dtype=float)
        z_all = np.asarray(self.all_snapshot_redshifts, dtype=float)
        snaps = np.array([int(np.argmin(np.abs(z_all - z))) for z in z_nodes])
        off = np.abs(z_all[snaps] - z_nodes)
        if np.any(off > 1e-3):
            raise ValueError("source.BH_emission_redshifts must be tree snapshot redshifts; "
                             f"{int(np.sum(off > 1e-3))} are not (max offset {off.max():.3g}).")
        order = np.argsort(z_nodes)[::-1]                   # high z first, as in the profiles
        return snaps[order]

    def bh_luminosity_history_on_groups(self, redshift_index: int, subhalo_to_group_map: np.ndarray,
                                        n_groups: int) -> np.ndarray:
        """(n_groups, n_emission_nodes) soft L_X [erg/s] of all BHs that end up in each group."""
        from ..precomputation.black_holes import (
            bh_lx_history_on_groups, tree_descendants, tree_snapshot_order)
        if getattr(self.parameters.source, "BH_emission_redshifts", None) is None:
            raise ValueError("bh_tree_luminosity is set but parameters.source.BH_emission_redshifts is None.")
        cache = self.load_tree_cache()
        lum = np.asarray(self.bh_tree_luminosity)
        if lum.shape != cache[1].shape:
            raise ValueError(f"bh_tree_luminosity has shape {lum.shape}, the tree cache {cache[1].shape}.")
        if self._bh_history_cache is None:
            next_prog = cache[5] if len(cache) >= 6 else self.load_tree_next_progenitor()
            self._bh_history_cache = (tree_descendants(cache[3], next_prog), tree_snapshot_order(cache[1]))
        descendant, order = self._bh_history_cache
        snap_now = int(self.snapshot_numbers[redshift_index])
        emission_snaps = self.bh_emission_snapshots()
        if snap_now not in set(emission_snaps.tolist()):
            logger.warning(f"Painted snapshot {snap_now} is not an emission node; its current emission "
                           "is only included through the neighbouring nodes. Add its redshift to "
                           "source.BH_emission_redshifts.")
        L = bh_lx_history_on_groups(cache, lum, descendant, snap_now, emission_snaps,
                                    subhalo_to_group_map, n_groups, snapshot_order=order)
        logger.info(f"z-index {redshift_index}: BH luminosity history for "
                    f"{int(np.count_nonzero(L.sum(axis=1)))} of {n_groups} groups.")
        return L

    def tree_values_on_groups(self, redshift_index: int, values: np.ndarray,
                              subhalo_to_group_map: np.ndarray, n_groups: int,
                              fill: float = 0.0) -> np.ndarray:
        """Map one value per tree-cache entry onto the FoF groups of a snapshot.

        Uses the tree entries at this snapshot with positive mass (FoF centrals only when the
        cache has a central mask, as for the alphas) and the same subhalo -> group projection.
        Groups without a tree entry get ``fill``.
        """
        cache = self.load_tree_cache()
        tree_halo_ids, tree_snap_num, tree_mass = cache[0], cache[1], cache[2]
        tree_is_central = cache[4] if len(cache) >= 5 else None
        values = np.asarray(values)
        if values.shape != tree_halo_ids.shape:
            raise ValueError(f"values has shape {values.shape}, the tree cache {tree_halo_ids.shape}.")

        snap_now = int(self.snapshot_numbers[redshift_index])
        rows = (tree_snap_num == snap_now) & (tree_mass > 0)
        if tree_is_central is not None:
            rows &= tree_is_central
        rows = np.flatnonzero(rows)

        out = np.full(n_groups, fill, dtype=np.float64)
        sub = tree_halo_ids[rows]
        in_range = (sub >= 0) & (sub < subhalo_to_group_map.size)
        groups = subhalo_to_group_map[sub[in_range]]
        valid = (groups >= 0) & (groups < n_groups)
        out[groups[valid]] = values[rows[in_range][valid]]
        logger.info(f"z-index {redshift_index}: BH/tree values for {int(valid.sum())} of {n_groups} groups "
                    f"({n_groups - int(valid.sum())} set to {fill}).")
        return out
