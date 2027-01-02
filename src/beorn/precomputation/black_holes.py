"""
Black Hole Evolution and Emission
"""
import logging
logger = logging.getLogger(__name__)

#General imports
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad,cumulative_trapezoid,trapezoid
import matplotlib.pyplot as plt
from time import time
from random import random

#seed random
rng = np.random.default_rng(seed=0)

#beorn
from ..cosmo import Hubble #Hubble parameter [yr-1]
from ..astro import f_star_Halo
from ..structs.parameters import Parameters
from ..constants import h_eV_sec, eV_per_erg,h__,Hz_per_eV
from .massaccretion import mass_accretion

#merger trees (optional: not needed by the emission / growth functions below)
try:
    import toolscosmo
    from toolscosmo import _merger_trees,merger_trees
except ImportError:
    toolscosmo = None


#constants to add
A = 2*1e-8

#Cosmological functions
def dtdz(z,parameters):
    return 1/((1+z)*Hubble(z,parameters))
def dzdt(z,parameters):
    return (1+z)*Hubble(z,parameters)

def z_to_t(zs,parameters):
    if not isinstance(zs,np.ndarray):
        return -quad(dtdz, zs,np.inf,args=(parameters))[0]
    return np.array([-quad(dtdz, z,np.inf)[0] for z in zs])

def t_to_z(ts,parameters):
    if not isinstance(ts,np.ndarray):
        return brentq(lambda z: z_to_t(z,parameters)-ts, -1, 3000)
    return np.array([brentq(lambda z: z_to_t(z,parameters)-t, -1, 3000) for t in ts])

def cosmic_time(z, parameters):
    """Age of the universe at redshift z in yr (flat LCDM, no radiation). Works on arrays."""
    Om = parameters.cosmology.Om
    OL = parameters.cosmology.Ol
    H0_yr = 100.0*parameters.cosmology.h0 / 977.8e9          # km/s/Mpc -> 1/yr
    return 2 / (3 * H0_yr * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * (1 + z)**-1.5)

def duty_cycle(M_BH,f0,gamma):
    #Compute the duty cycle of black hole accretion as a function of black hole mass.
    #TODO still constant, find appropriate values for f0 and gamma
    return f0
    #return f0/(1+(1e6/M_BH)**gamma)


"""
def get_scattered_parameters(parameters,N):

    f0s = rng.normal(parameters.source.f0,parameters.source.f0_sig,N)
    f0s = np.maximum(f0s,0)
    Mseeds = rng.normal(parameters.source.M_seed,parameters.source.M_seed_sig,N)
    Mseeds = np.maximum(Mseeds,0)
    ps = rng.normal(parameters.source.p_merge,parameters.source.p_merge_sig,N)
    ps = np.maximum(ps,0)
    xis = rng.normal(parameters.source.xi,parameters.source.xi_sig,N)
    xis = np.maximum(xis,0)

    return f0s,Mseeds,ps,xis
"""
# --------------------------------------------------------------------------
# Physical constants (cgs)
# --------------------------------------------------------------------------
C_CGS = 2.99792458e10                              # speed of light [cm/s]
L_SUN = 3.828e33                                   # solar luminosity [erg/s]
H_ERG_S = 6.62607015e-27                           # Planck constant [erg s]
H_EV_S = 4.135667696e-15                           # Planck constant [eV s]
MSUN_PER_YR_TO_G_PER_S = 1.98847e33 / 3.15576e7    # 1 Msun/yr in g/s (~6.30e25)

# --------------------------------------------------------------------------
# Shen et al. (2020), Table 1: K_band = L_bol / L_band,
#   K = c1 (L_bol / 1e10 Lsun)^k1 + c2 (L_bol / 1e10 Lsun)^k2
# --------------------------------------------------------------------------
KX_SOFT = (5.712, -0.026, 17.67, 0.278)   # 0.5 - 2 keV  -> SED normalisation
KX_HARD = (4.073, -0.026, 12.60, 0.278)   # 2 - 10 keV   -> obscured fraction

# --------------------------------------------------------------------------
# Ueda et al. (2014) obscured fraction (psi_43.75 = 0.73 is their z >= 2 value),
# defined in terms of the intrinsic 2-10 keV luminosity.
# --------------------------------------------------------------------------
PSI_4375, BETA_PSI, PSI_MIN, PSI_MAX = 0.73, 0.24, 0.2, 0.84


def _bolometric_correction(L_bol, coeffs):
    """Shen+2020 bolometric correction; L_bol in erg/s."""
    c1, k1, c2, k2 = coeffs
    x = L_bol / (1e10 * L_SUN)
    return c1 * x**k1 + c2 * x**k2


def _obscured_fraction(L_HX):
    """Ueda+2014 obscured fraction; L_HX = intrinsic 2-10 keV luminosity in erg/s."""
    return np.clip(PSI_4375 - BETA_PSI * (np.log10(L_HX) - 43.75), PSI_MIN, PSI_MAX)


def _powerlaw_norm(nu_min, nu_max, alpha):
    """A such that  int_{nu_min}^{nu_max} A nu^-alpha dnu = 1  (analytic, exact)."""
    if np.isclose(alpha, 1.0):
        return 1.0 / np.log(nu_max / nu_min)
    return (1.0 - alpha) / (nu_max**(1.0 - alpha) - nu_min**(1.0 - alpha))


def eps_xray_BH(nu_, parameters, Mdot_BH):
    """Spectral X-ray photon emissivity of accreting central BHs, per unit
    (time-averaged) BH gas accretion rate.

    Implements Eqs. 9-13, 16, 17 of Vecchi (2023)

    Args:
        nu_ (float or array): Rest-frame photon frequency [Hz].
        parameters (Parameters): Model parameters container.
        Mdot_BH (float or array): Time-averaged BH *gas* accretion rate [Msun/yr]
            (Eq. 8 -- mergers do not radiate). If your masses are in Msun/h,
            divide by h before calling.
        mdot_is_growth_rate (bool): True if Mdot_BH is dM_BH,gas/dt as in Eq. 8
            (which already contains the (1-eps_r) factor). False if it is the
            inflow rate onto the BH.
        absorb_below_Emin (bool): False (thesis convention): the SED is normalised over
            [E_min, E_max], so L_X is redistributed when E_min changes.
            True: the SED is normalised over the 0.5-2 keV band in which L_X is defined
            and photons below E_min are removed (E_min acts as host absorption).

    Returns:
        float or array: Photon emission rate per unit frequency per unit accretion
        rate [photons s^-1 Hz^-1 (Msun/yr)^-1]. Shape = broadcast of nu_ with Mdot_BH,
        as in the original implementation (the caller must align the axes).
    """
    nu = np.asarray(nu_, dtype=float)
    Mdot = np.asarray(Mdot_BH, dtype=float)

    # --- Model parameters: adapt the attribute names to your Parameters class -------
    f_duty = 1               # duty cycle assumed 1 for now
    alpha = parameters.source.BH_spectral_index          # energy spectral index (1.5)
    f_X_BH = 1                # extra scaling of the BH X-ray emission (1)
    E_min = parameters.source.energy_cutoff_min_xray     # [eV], same E_min as for HMXBs (MCMC param)
    E_max = parameters.source.energy_cutoff_max_xray     # [eV], 2000
    e_r = parameters.source.e_r                            # must equal eps_r used in the BH growth (Eq. 4)
    # ---------------------------------------------------------------------------------

    # Radiated energy per unit accreted mass [erg/g]
    rad_eff = e_r #MBHdot is the mass gained not the accreted gas
    erg_per_Msun_yr = rad_eff * C_CGS**2 * MSUN_PER_YR_TO_G_PER_S   # [erg/s per Msun/yr]

    # Luminosity while active (Eq. 9 divided by the duty cycle) [erg/s]
    L_act = erg_per_Msun_yr * Mdot / f_duty
    active = L_act > 0.0
    L_safe = np.where(active, L_act, 1.0)   # dummy value avoids log10(0)/0**k warnings

    # Bolometric corrections (Eq. 11) and obscured fraction (Eq. 12)
    K_soft = _bolometric_correction(L_safe, KX_SOFT)
    K_hard = _bolometric_correction(L_safe, KX_HARD)
    psi = _obscured_fraction(L_safe / K_hard)

    # Unobscured soft-X-ray energy output per unit time-averaged accretion
    # [erg/s per Msun/yr] (Eqs. 10, 13). Zero where nothing accretes.
    LX_per_mdot = np.where(active, f_X_BH * erg_per_Msun_yr / K_soft * (1.0 - psi), 0.0)

    # Spectral shape I(nu) = A nu^-alpha (Eq. 17), with int I dnu = 1 over the norm band
    nu_min = E_min / H_EV_S
    nu_max = E_max / H_EV_S
    A = _powerlaw_norm(nu_min, nu_max, alpha)

    in_band = (nu >= nu_min) & (nu <= nu_max)
    I_nu = np.where(in_band, A * nu**(-alpha), 0.0)     # [1/Hz]

    # Energy -> photon number: divide by h nu
    return LX_per_mdot * I_nu / (H_ERG_S * nu)


#MERGER TREES
"""def Theta_Orbit():
    #samples lognormal 
    log10 = norm(loc=-0.14,scale=0.26).rvs(random_state=rng)
    return 10**log10

def dynamical_time(z,parameters):
    return 0.1 * np.pi /Hubble(z,parameters) #in years

def merging_time(z,M_host,M_sat,parameters):
    return Theta_Orbit() * dynamical_time(z,parameters) * M_host/M_sat * 0.3722 /np.log(M_host/M_sat)
"""
def cosmic_time(z, parameters):
    """Age of the universe at redshift z in yr (flat LCDM, no radiation). Works on arrays."""
    Om = parameters.cosmology.Om
    OL = parameters.cosmology.Ol
    H0_yr = 100.0*parameters.cosmology.h0 / 977.8e9          # km/s/Mpc -> 1/yr
    return 2 / (3 * H0_yr * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * (1 + z)**-1.5)


T_EDD_YR = 4.5e8          # Salpeter/Eddington time M c^2 / L_Edd [yr] (= 1/A, A = 2.22e-9 /yr)
L_EDD_PER_MSUN = 1.26e38  # Eddington luminosity per solar mass [erg/s/Msun]


def BH_efold_time(parameters):
    """e-folding time [yr] of a BH growing at Eddington ratio f0 with radiative efficiency e_r."""
    e_r, f0 = parameters.source.e_r, parameters.source.f0
    if f0 <= 0:
        return np.inf          # f0 = 0: no accretion, BHs don't grow (and emit nothing)
    return e_r / ((1.0 - e_r) * f0) * T_EDD_YR


def BH_growth_rate(M_BH, parameters):
    """BH growth rate (Eq. 4) in Msun/yr for BH mass M_BH in Msun:
    dM/dt = f0 (1 - e_r) / e_r * M / t_Edd  (the 1/t_Edd = A factor was missing before)."""
    return np.asarray(M_BH, dtype=float) / BH_efold_time(parameters)   # [Msun/yr]


def BH_xray_luminosity(M_BH, parameters):
    """unobscured soft X-ray luminosity [erg/s] of a BH of mass M_BH [Msun] accreting at
    Eddington ratio f0: L_bol = f0 L_Edd, then the Shen+2020 bolometric correction and the
    Ueda+2014 obscured fraction, as in eps_xray_BH."""
    M = np.asarray(M_BH, dtype=float)
    L_bol = parameters.source.f0 * L_EDD_PER_MSUN * M
    active = L_bol > 0
    L_safe = np.where(active, L_bol, 1.0)
    K_soft = _bolometric_correction(L_safe, KX_SOFT)
    K_hard = _bolometric_correction(L_safe, KX_HARD)
    psi = _obscured_fraction(L_safe / K_hard)
    return np.where(active, L_bol / K_soft * (1.0 - psi), 0.0)


def sed_shape_BH(nu_, parameters):
    """Photon spectrum per unit soft X-ray luminosity [photons s^-1 Hz^-1 per (erg/s)]:
    I(nu)/(h nu), I = A nu^-alpha normalised over [E_min, E_max] (Eq. 17).
    eps_xray_BH(nu, p, Mdot) == (L_X per Mdot) * sed_shape_BH(nu, p)."""
    nu = np.asarray(nu_, dtype=float)
    alpha = parameters.source.BH_spectral_index
    nu_min = parameters.source.energy_cutoff_min_xray / H_EV_S
    nu_max = parameters.source.energy_cutoff_max_xray / H_EV_S
    A = _powerlaw_norm(nu_min, nu_max, alpha)
    I_nu = np.where((nu >= nu_min) & (nu <= nu_max), A * nu ** (-alpha), 0.0)
    return I_nu / (H_ERG_S * nu)



def _bh_seed_mass(z, M_halo, parameters, stellar_seeding=True):
    """Seed mass [Msun] for halos without a BH (0 where they don't qualify).
    Same rules as compute_BH_from_tree. M_halo in Msun/h, z per halo."""
    M_halo = np.asarray(M_halo, dtype=float)
    M_halo_msun = M_halo / parameters.cosmology.h0
    if stellar_seeding:
        Ob, Om = parameters.cosmology.Ob, parameters.cosmology.Om
        M_star = Ob / Om * f_star_Halo(parameters, M_halo) * M_halo_msun     # f_star_Halo takes Msun/h
        return np.where((M_star > parameters.source.stellar_seeding_threshold) & (z > parameters.source.z_seed_min), parameters.source.M_seed, 0.0)
    return np.where((M_halo_msun > 1e5) & (z > 13) & (z < 25), float(parameters.source.M_seed), 0.0)


def _side_progenitor_pairs(tree_main_progenitor, tree_next_progenitor):
    """(progenitor, descendant) index pairs for every NON-main progenitor, by walking the
    NextProgenitor chain that starts at each entry's first (main) progenitor."""
    desc = np.flatnonzero(tree_main_progenitor >= 0)
    prog = tree_next_progenitor[tree_main_progenitor[desc]]
    pairs_p, pairs_d = [], []
    for _ in range(tree_main_progenitor.size):               # chain length bound; ends far earlier
        keep = prog >= 0
        if not keep.any():
            break
        desc, prog = desc[keep], prog[keep]
        pairs_p.append(prog)
        pairs_d.append(desc)
        prog = tree_next_progenitor[prog]
    if not pairs_p:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(pairs_p), np.concatenate(pairs_d)

def bh_emission_redshifts(snapshot_redshifts, z_max, z_min, every=1):
    """Emission-time nodes for history-based BH painting: the tree snapshot redshifts in
    [z_min, z_max] (every ``every``-th one), high z first. Use the result for
    ``parameters.source.BH_emission_redshifts``; it has to cover every snapshot you paint."""
    z = np.asarray(snapshot_redshifts, dtype=float)
    sel = np.flatnonzero((z >= z_min - 1e-6) & (z <= z_max + 1e-6))
    keep = sel[::-1][::every][::-1]                  # always keep the lowest-z (latest) snapshot
    return z[keep]


def tree_descendants(tree_main_progenitor, tree_next_progenitor):
    """Descendant index of every tree entry (-1 = none), from the main/next progenitor pointers."""
    main_prog = np.asarray(tree_main_progenitor)
    desc = np.full(main_prog.size, -1, np.int64)
    d = np.flatnonzero(main_prog >= 0)
    desc[main_prog[d]] = d
    q, dd = _side_progenitor_pairs(main_prog, np.asarray(tree_next_progenitor))
    desc[q] = dd
    return desc


def bh_lx_history_on_groups(tree_cache, tree_luminosity, descendant, snap_now, emission_snaps,
                            subhalo_to_group_map, n_groups, snapshot_order=None):
    """Soft X-ray luminosity [erg/s] at each emission snapshot, summed over all BHs whose
    descendants end up in each FoF group at ``snap_now``.

    Every tree entry at or before ``snap_now`` is labelled with the group its descendant chain
    ends in (centrals and satellites at ``snap_now`` both map to their group), walking back one
    snapshot at a time. Each entry has exactly one descendant, so every BH's emission is counted
    once: main branch, BHs that merged later, side branches and satellites alike.

    Returns:
        np.ndarray (n_groups, len(emission_snaps)), float64 (erg/s values exceed the float32
        range). Columns for snapshots after ``snap_now`` are 0.
    """
    ids, snap_num, mass = tree_cache[0], tree_cache[1], tree_cache[2]
    order, bounds = snapshot_order if snapshot_order is not None else tree_snapshot_order(snap_num)
    rows_at = lambda s: order[bounds[s]:bounds[s + 1]]
    lum = np.asarray(tree_luminosity)

    label = np.full(snap_num.size, -1, np.int32)                      # group each entry ends up in
    rows = rows_at(snap_now)
    rows = rows[mass[rows] > 0]
    sub = ids[rows]
    ok = (sub >= 0) & (sub < subhalo_to_group_map.size)
    g = np.full(rows.size, -1, np.int64)
    g[ok] = subhalo_to_group_map[sub[ok]]
    label[rows] = np.where((g >= 0) & (g < n_groups), g, -1)

    col = {int(s): k for k, s in enumerate(emission_snaps)}
    L = np.zeros((n_groups, len(emission_snaps)), np.float64)
    for s in range(int(snap_now), -1, -1):                            # back in time
        rows = rows_at(s)
        if rows.size == 0:
            continue
        if s < snap_now:
            d = descendant[rows]
            label[rows] = np.where(d >= 0, label[np.maximum(d, 0)], -1)
        if s in col:
            r = rows[(label[rows] >= 0) & (lum[rows] > 0)]
            L[:, col[s]] = np.bincount(label[r], weights=lum[r], minlength=n_groups)
    return L


def tree_snapshot_order(tree_snap_num):
    """``(order, bounds)``: tree entries sorted by snapshot; entries of snapshot s are
    ``order[bounds[s]:bounds[s + 1]]``."""
    order = np.argsort(tree_snap_num, kind="stable")
    bounds = np.searchsorted(tree_snap_num[order], np.arange(int(tree_snap_num.max()) + 2))
    return order, bounds


def evolve_black_holes_on_tree(tree_cache, snapshot_redshifts, parameters, tree_next_progenitor=None,
                               seed=None, stellar_seeding=True):
    """Black-hole mass [Msun] of every entry of a merger-tree cache, on all branches.

    Same model as compute_BH_from_tree (without the merger delay), run forward in time over
    the flat tree, one snapshot at a time:
      * every entry inherits its main progenitor's BH, grown by exp(dt / tau) (Eddington
        ratio f0; tau = BH_efold_time = 1 / (A f0));
      * every NON-main progenitor (NextProgenitor chain) with a BH merges into the descendant
        if M_prog / M_main_progenitor > xi, with probability p_merge. Its BH is grown to the
        descendant's time like the main one;
      * an entry that gets no BH this way is seeded (_bh_seed_mass: 1e4 Msun once
        M_star > 1e6 Msun, or M_seed for M_halo > 1e5 Msun at 13 < z < 25 without stellar seeding).
    Side branches are evolved like any other branch, so every subhalo has its own BH until
    it merges. Without NextProgenitor pointers nothing merges (main branches only).

    Args:
        tree_cache: the tuple returned by ``loader.load_tree_cache()``
            (ids, snap, mass [1e10 Msun/h], main_progenitor[, is_central[, next_progenitor]]).
        snapshot_redshifts: redshift of every snapshot, indexed by snapshot number.
        parameters: BEoRN parameters (source.f0, e_r, p_merge, xi, M_seed; cosmology).
        tree_next_progenitor: NextProgenitor pointers (absolute cache indices, -1 = none), if
            tree_cache doesn't contain them as its 6th array.
        seed: seed of the random generator for the merger draws.
        stellar_seeding: seeding rule, as in compute_BH_from_tree.

    Returns:
        np.ndarray (float32), one BH mass per tree entry; 0 where there is no BH.
    """
    _, tree_snap_num, tree_mass, tree_main_progenitor = tree_cache[:4]
    if tree_next_progenitor is None and len(tree_cache) >= 6:
        tree_next_progenitor = tree_cache[5]
    z_snap = np.asarray(snapshot_redshifts, dtype=float)
    if np.any(np.diff(z_snap) >= 0):
        raise ValueError("snapshot_redshifts must decrease with snapshot number.")
    t_snap = cosmic_time(z_snap, parameters)              # [yr], increasing with snapshot number
    tau = BH_efold_time(parameters)
    xi, p_merge = float(parameters.source.xi), float(parameters.source.p_merge)
    rng = np.random.default_rng(seed)
    n = tree_snap_num.size

    # side progenitors, their merger decision (drawn once), sorted by the descendant's snapshot
    if tree_next_progenitor is None:
        logger.warning("No NextProgenitor pointers: BHs are evolved without mergers.")
        pair_p = pair_d = np.zeros(0, np.int64)
    else:
        pair_p, pair_d = _side_progenitor_pairs(tree_main_progenitor, np.asarray(tree_next_progenitor))
        m_main = tree_mass[tree_main_progenitor[pair_d]].astype(np.float64)
        ratio = np.divide(tree_mass[pair_p], m_main, out=np.full(pair_p.size, np.inf), where=m_main > 0)
        merges = (tree_mass[pair_p] > 0) & (ratio > xi) & (rng.random(pair_p.size) < p_merge)
        pair_p, pair_d = pair_p[merges], pair_d[merges]
        order = np.argsort(tree_snap_num[pair_d], kind="stable")
        pair_p, pair_d = pair_p[order], pair_d[order]
    pair_snap = tree_snap_num[pair_d]

    bh = np.zeros(n, dtype=np.float32)
    for snap in range(z_snap.size):                       # forward in time
        rows = np.flatnonzero(tree_snap_num == snap)
        if rows.size == 0:
            continue
        alive = tree_mass[rows] > 0

        # main progenitor, grown to now
        prog = tree_main_progenitor[rows]
        has_prog = prog >= 0
        safe = np.where(has_prog, prog, 0)                # never index with a -1 terminator
        has_prog &= tree_mass[safe] > 0
        m_prev = np.where(has_prog, bh[safe], 0.0)
        m_bh = m_prev * np.exp((t_snap[snap] - t_snap[tree_snap_num[safe]]) / tau)

        # merging side progenitors, grown to now
        lo, hi = np.searchsorted(pair_snap, [snap, snap + 1])
        if hi > lo:
            q, d = pair_p[lo:hi], pair_d[lo:hi]
            m_q = bh[q] * np.exp((t_snap[snap] - t_snap[tree_snap_num[q]]) / tau)
            m_bh += np.bincount(np.searchsorted(rows, d), weights=m_q, minlength=rows.size)

        # seed where nothing came in
        no_bh = m_bh <= 0
        if no_bh.any():
            m_bh[no_bh] = _bh_seed_mass(z_snap[snap], tree_mass[rows[no_bh]] * 1e10,
                                        parameters, stellar_seeding)
        bh[rows] = np.where(alive, m_bh, 0.0)
        logger.debug(f"snapshot {snap}: {int(hi - lo)} BH mergers")
    return bh

def plot_bh_main_branches(tree_cache, bh_tree_masses, snapshot_redshifts, parameters,
                          n_branches=20, snapshot=None, stratify=True, seed=0, axes=None,
                          color_by="bh"):
    """Plot the main-branch BH mass histories M_BH(z) of a random subset of halos.

    Halos are drawn among the entries with a BH at ``snapshot`` (FoF centrals only when the
    cache has a central mask) and followed back along their main progenitors. The top panel
    shows M_BH(z), the bottom one the halo mass M_h(z) of the same branches. Lines are coloured
    by their mass at the selected snapshot; circles mark where each BH is seeded.

    Args:
        tree_cache: tuple from ``loader.load_tree_cache()`` (ids, snap, mass [1e10 Msun/h],
            main_progenitor[, is_central, ...]).
        bh_tree_masses: BH mass per tree entry, from ``evolve_black_holes_on_tree``.
        snapshot_redshifts: redshift per snapshot number (``loader.all_snapshot_redshifts``).
        parameters: BEoRN parameters (for h0).
        n_branches: number of branches to draw.
        snapshot: snapshot number to select at (default: the last snapshot in the tree).
        stratify: pick halos spread evenly in log mass (of ``color_by``) instead of uniformly
            at random (a uniform draw returns almost only the smallest halos).
        seed: random seed for the selection.
        axes: optional pair of matplotlib axes (BH mass, halo mass).
        color_by: "bh" to colour by the BH mass at ``snapshot``, "halo" for the halo mass there.

    Returns:
        (fig, axes, roots): the figure, the two axes and the tree indices of the drawn halos.
    """
    import matplotlib as mpl

    snap_num, mass, main_prog = tree_cache[1], tree_cache[2], tree_cache[3]
    is_central = tree_cache[4] if len(tree_cache) >= 5 else None
    bh = np.asarray(bh_tree_masses, dtype=float)
    z_snap = np.asarray(snapshot_redshifts, dtype=float)
    to_msun = 1e10 / parameters.cosmology.h0
    if color_by not in ("bh", "halo"):
        raise ValueError(f"color_by must be 'bh' or 'halo', not {color_by!r}")

    if snapshot is None:
        snapshot = int(snap_num.max())
    pool = (snap_num == snapshot) & (mass > 0) & (bh > 0)
    if is_central is not None:
        pool &= is_central
    pool = np.flatnonzero(pool)
    if pool.size == 0:
        raise ValueError(f"No halo with a black hole at snapshot {snapshot}.")

    # log10 of the colouring mass [Msun] at the selected snapshot, for every candidate
    log_sel = np.log10(bh[pool] if color_by == "bh" else mass[pool] * to_msun)

    rng = np.random.default_rng(seed)
    n = min(n_branches, pool.size)
    if stratify:
        # one halo from each of n equally wide log-mass bins (fewer if bins are empty)
        edges = np.linspace(log_sel.min(), log_sel.max() + 1e-9, n + 1)
        which = np.digitize(log_sel, edges) - 1
        picks = [rng.choice(np.flatnonzero(which == k)) for k in range(n) if np.any(which == k)]
        rest = np.setdiff1d(np.arange(pool.size), picks)
        if len(picks) < n and rest.size:                     # top up from the rest
            picks += list(rng.choice(rest, size=min(n - len(picks), rest.size), replace=False))
        picks = np.array(picks)
    else:
        picks = rng.choice(pool.size, size=n, replace=False)
    roots, final_log = pool[picks], log_sel[picks]

    if axes is None:
        fig, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True, layout="constrained",
                                 gridspec_kw={"height_ratios": [2, 1]})
    else:
        fig = axes[0].figure
    ax_bh, ax_h = axes

    norm = mpl.colors.Normalize(final_log.min(), max(final_log.max(), final_log.min() + 1e-3))
    cmap = mpl.colormaps["viridis"]

    for root, lm in zip(roots, final_log):
        branch = [root]                                      # follow the main progenitors back
        while main_prog[branch[-1]] >= 0 and mass[main_prog[branch[-1]]] > 0:
            branch.append(main_prog[branch[-1]])
        branch = np.array(branch[::-1])                      # high z -> low z
        z = z_snap[snap_num[branch]]
        m_bh = bh[branch]
        colour = cmap(norm(lm))

        has = m_bh > 0
        ax_bh.plot(z[has], m_bh[has], color=colour, lw=1.5)
        ax_h.plot(z, mass[branch] * to_msun, color=colour, lw=1.5)
        if has.any():                                        # seed: first snapshot with a BH
            k = np.flatnonzero(has)[0]
            ax_bh.plot(z[k], m_bh[k], "o", ms=6, mfc="white", mec=colour, mew=1.5, zorder=3)

    for ax in axes:
        ax.set_yscale("log")
        ax.grid(True, which="major", alpha=0.3)
    ax_bh.invert_xaxis()                                     # shared x: time runs left to right
    ax_bh.set_ylabel(r"$M_{\rm BH}$ [$M_\odot$]")
    ax_h.set_ylabel(r"$M_h$ [$M_\odot$]")
    ax_h.set_xlabel("redshift $z$")
    ax_bh.set_title(f"{len(roots)} main branches, selected at snapshot {snapshot} "
                    f"($z = {z_snap[snapshot]:.2f}$)")
    ax_bh.plot([], [], "o", mfc="white", mec="0.3", mew=1.5, ls="none", label="seeded")
    ax_bh.legend(loc="upper left", frameon=False)
    what = r"M_{\rm BH}" if color_by == "bh" else r"M_h"
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes,
                 label=rf"$\log_{{10}}({what} / M_\odot)$ at $z = {z_snap[snapshot]:.2f}$")
    return fig, axes, roots



def Ngdot_ion_BH(M_BH, parameters, f_pl=0.5):
    """Ionizing photons/s from one BH of mass M_BH [Msun]."""

    f0 = parameters.source.f0
    alpha = parameters.source.BH_UV_al
    f_esc = parameters.source.f_esc
    E_max = 200.0
    eV = 1.602176634e-12                       # erg
    kT = 1e3 * M_BH**-0.25                     # eV
    E = np.geomspace(1e-4 * kT, 1e5, 4000)     # eV
    T = np.geomspace(1e-4 * kT, kT, 400)
    x = np.minimum(E[:, None] / T, 700)
    disc = np.trapezoid(T**(-11/3) * E[:, None]**3 / np.expm1(x), T, axis=1)
    pl = np.where(E >= kT, E**-alpha, 0.0)
    shape = ((1 - f_pl) * disc / np.trapezoid(disc, E)
             + f_pl * pl / np.trapezoid(pl, E))           # integrates to 1
    L_bol = f0 * L_EDD_PER_MSUN * M_BH                    # erg/s
    ion = (E >= 13.6) & (E <= E_max)
    return f_esc * L_bol / eV * np.trapezoid(shape[ion] / E[ion], E[ion])