import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import splrep, splev
from time import time
from scipy.integrate import quad,cumulative_trapezoid,trapezoid

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import toolscosmo
from toolscosmo import _merger_trees,merger_trees

#BEORN
from beorn.cosmo import Hubble #Hubble parameter [yr-1]
import beorn.structs.parameters
from beorn.astro import f_star_Halo
from beorn.constants import h_eV_sec, eV_per_erg,h__,Hz_per_eV
from beorn.precomputation.massaccretion import mass_accretion,mass_accretion_derivative
from beorn.precomputation.black_holes import evolve_black_holes_on_tree
from random import random,seed
from scipy.stats import lognorm,norm
from time import time

parameters = beorn.structs.Parameters()

## Simulation grid — must match the THESAN data
parameters.simulation.Lbox  = 64.6917#95.5    # comoving Mpc/h
parameters.simulation.Ncell = 128     # grid resolution for painting
parameters.simulation.cores = 1

## Merger tree settings
parameters.source.mass_accretion_lookback = 10   # lookback snapshots for alpha fit
parameters.source.alpha_fallback          = 'mean'  # fallback for halos not in tree

## Solver: redshift grid and alpha bins
# Covering z = 6–10 is sufficient for a single-snapshot tutorial at z≈7.4.
# Widen this range if you want to paint multiple snapshots.
parameters.solver.redshifts                 = np.arange(20.0, 5.5, -0.5)
parameters.solver.halo_mass_accretion_alpha = np.linspace(0, 5, 26)  # 25 bins, 0–5
parameters.solver.halo_mass_bin_min         = 1e8 
# Upper limit must cover the most massive halo in the box at every snapshot.
# At z≈7.4 in THESAN-DARK 2 the most massive halos reach ~a few × 10¹³ M☉;
# halos above this limit fall outside all profile bins and raise an AssertionError.
parameters.solver.halo_mass_bin_max         = 5e14
parameters.solver.halo_mass_nbin            = 40
#parameters.solver.profile_integrator        = 'vectorized'  # 'loop' or 'vectorized'

## Cosmology (Planck 2015, matching THESAN)
parameters.cosmology.Om  = 0.3089
parameters.cosmology.Ob  = 0.0486
parameters.cosmology.Ol  = 1 - 0.3089
parameters.cosmology.h0  = 0.6774

## Source model — 'boosted' model from Moll (2025) / Schaeffer et al. (2023)
parameters.source.f_st   = 0.1
parameters.source.Mp     = 2.8e10 * parameters.cosmology.h0   # pivot mass
parameters.source.g1     = 0.49
parameters.source.g2     = -0.61
parameters.source.g3     = 4
parameters.source.g4     = -4
parameters.source.halo_mass_min = 1e9

# X-ray
parameters.source.energy_cutoff_min_xray = 500
parameters.source.energy_cutoff_max_xray = 2000
parameters.source.energy_min_sed_xray    = 200
parameters.source.energy_max_sed_xray    = 2000
parameters.source.alS_xray               = 1.5
parameters.source.xray_normalisation     = 0.3 * 3.4e40

# Lyman-alpha
parameters.source.n_lyman_alpha_photons = 9690

# Ionisation
parameters.source.Nion    = 2000
parameters.source.f0_esc  = 0.2
parameters.source.pl_esc  = 0.5

#black holes
parameters.source.f0 = 0.1
parameters.source.M_seed = 1e4
parameters.source.xi = 0.01
parameters.source.p_merge = 0.5
parameters.source.stellar_seeding_threshold = 1e6

descendant_halo_mass_max = 10**(10.5)
descendant_halo_mass_min = 1.5*10**(9)
desendant_halo_mass_N = 1
z_max = 30
z_start = 8


new_halo_mass_min = 1e5

descendant_halo_masses = np.logspace(np.log10(descendant_halo_mass_min),np.log10(descendant_halo_mass_max),desendant_halo_mass_N)
def compute_merger_tree(descendant_halo_mass,z_max,z0):
    #calculate main branch
    Mtree_sim = merger_trees.MergerTree(descendant_halo_mass,z0,z_max,new_halo_mass_min)
    Mtree_sim.h = 0.67

    Mtree_sim.run(verbose=False)

    z_tree = np.array(Mtree_sim.main_branch_history['redshift'].tolist())
    Mh_tree = np.array(Mtree_sim.main_branch_history['mass_msun'].tolist()) 
    z_sub = np.array(Mtree_sim.subhalo_history['redshift'].tolist())
    M_sub = np.array(Mtree_sim.subhalo_history['mass_msun'].tolist())
    whole_history = [z_tree, Mh_tree]

    #get the mergers indexes 
    nearest_long = np.abs(z_sub[:, None] - z_tree[None, :]).argmin(axis=1)

    #go through the history of the halo from high redshift to low redshift
    for i in range(len(z_tree)-1,-1,-1):

        #for a massive enough subhalo compute the history
        short_idx = np.where(nearest_long == i)[0]

        for j in short_idx:
            if M_sub[j] > new_halo_mass_min*10:
                subhist = compute_merger_tree(M_sub[j], z_max, z_sub[j])
                whole_history.append(subhist)
            else:
                whole_history.append([np.atleast_1d(z_sub[j]), np.atleast_1d(M_sub[j])])
    
    return whole_history
start = time()
trees = [compute_merger_tree(Mh,z_max,z_start) for Mh in descendant_halo_masses]
print(time()-start)


def plot_merger_tree(whole_history,ax, main_progenitor,label):
    if main_progenitor:
        m = whole_history[1] >0.0
        ax.plot(whole_history[0][m], whole_history[1][m], lw=1.5, label=label,color='blue')
    else:
        m = whole_history[1] >0.0
        ax.plot(whole_history[0][m], whole_history[1][m], lw=1.0,ls="--")
    for i in range(2,len(whole_history)):
        if whole_history[i] is not None: #and random()< 0.1:
            plot_merger_tree(whole_history[i],ax,False,None)

fig,ax = plt.subplots(1, 1, figsize=(7, 7))

def get_main(hist,parameters):
    Mh = hist[1]
    z = hist[0]
    
    dMh_dt = np.zeros((len(z)))
    dMh_dt[:-1] = (Mh[1:]-Mh[:-1])/(z[:-1]-z[1:])#* dzdt((z[1:]+z[:-1])/2,parameters) 
    dMh_dt[-1] = dMh_dt[-2] 
    
    
    return Mh,moving_average(moving_average(dMh_dt,20),20)


for i in range(desendant_halo_mass_N):

    plot_merger_tree(trees[i],ax,True,f"{np.log10(descendant_halo_masses[i]):.2f}")

plt.yscale("log")
plt.show()
