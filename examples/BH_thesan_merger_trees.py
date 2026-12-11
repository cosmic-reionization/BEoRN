import os
import numpy as np
from tqdm import tqdm
from pathlib import Path
import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import gridspec
from time import time
from random import randint

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import beorn
from beorn.particle_mapping import map_particles_to_mesh
from beorn.cosmo import Hubble
#import thesan tree loader


import matplotlib as mpl
mpl.rcParams.update({
    'font.size': 14, 'axes.labelsize': 14,
    'xtick.labelsize': 12, 'ytick.labelsize': 12,
    'legend.fontsize': 12, 'axes.titlesize': 14,
})

# ── Paths ──────────────────────────────────────────────────────────────────
# FILE_ROOT: root of the THESAN-DARK data tree.  Expected layout:
#   FILE_ROOT/output/groups_*/          ← FoF group catalogs
#   FILE_ROOT/output/snapdir_*/         ← DM particle snapshots
#   FILE_ROOT/postprocessing/offsets/   ← subhalo offset files
#   FILE_ROOT/postprocessing/trees/LHaloTree/  ← raw LHaloTree HDF5 files
# FILE_ROOT  = Path(os.environ.get("PROJECT", "input")) / "Thesan-Dark-2"
FILE_ROOT = Path(r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2")

# CACHE_ROOT: intermediate results (radiation profiles, tree cache)
# CACHE_ROOT = Path("cache")
CACHE_ROOT = Path(r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\cache")
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_FILE = CACHE_ROOT / "Thesan-Dark-2_tree_cache.hdf5"

# OUTPUT_ROOT: where painted signal cubes are written
# OUTPUT_ROOT = Path(os.environ.get("SCRATCH", "output"))
OUTPUT_ROOT = Path(r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\output")


# ── Snapshot to inspect ────────────────────────────────────────────────────
# Snap 49 ≈ z=7.4 in THESAN-DARK 2; adjust if your download differs.
SNAP_IDX = 49

# ── Resolution flag ────────────────────────────────────────────────────────
IS_HIGH_RES    = False  # True for THESAN-DARK 1 (2100³ particles)
PARTICLE_COUNT = 2100**3 if IS_HIGH_RES else 1050**3

h = 0.6774
parameters = beorn.structs.Parameters()

## Simulation grid — must match the THESAN data
parameters.simulation.Lbox  = 95.5    # comoving Mpc/h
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
parameters.source.energy_cutoff_max_xray = 10000
parameters.source.energy_min_sed_xray    = 200
parameters.source.energy_max_sed_xray    = 10000
parameters.source.alS_xray               = 1.5
parameters.source.xray_normalisation     = 0.3 * 3.4e40

# Lyman-alpha
parameters.source.n_lyman_alpha_photons = 9690

# Ionisation
parameters.source.Nion    = 2000
parameters.source.f0_esc  = 0.2
parameters.source.pl_esc  = 0.5

#Black Hole parameters
parameters.source.f0 = 0.1
parameters.source.M_seed = 100
parameters.source.p_merge = 0.5
parameters.source.xi = 0.01

parameters.cosmo_sim.file_root = r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2"

#eddington accretion for 0.1 radiative efficiency
A = 2*1e-8

#LOAD THESAN

loader = loader = beorn.load_input_data.ThesanLoader(parameters,cache_file=CACHE_FILE,is_high_res=IS_HIGH_RES)

print(f"Loaded {loader.redshifts.size} snapshots: "
      f"z = {loader.redshifts.max():.2f} → {loader.redshifts.min():.2f}")

tree_ids,tree_snapnum,tree_mass,tree_main = loader.load_tree_cache()
print("tree ids",len(tree_ids))
print("tree snapshots", len(tree_snapnum))
print("tree mass", len(tree_mass))
print("tree main progenitor", len(tree_main))

#Cosmological functions
def dtdz(z,parameters):
    return 1/((1+z)*Hubble(z,parameters))
def dzdt(z,parameters):
    return (1+z)*Hubble(z,parameters)

def cosmic_time(z, parameters):
    """Age of the universe at redshift z in yr (flat LCDM, no radiation). Works on arrays."""
    Om = parameters.cosmology.Om
    OL = parameters.cosmology.Ol
    H0_yr = 100.0*parameters.cosmology.h0 / 977.8e9          # km/s/Mpc -> 1/yr
    return 2 / (3 * H0_yr * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * (1 + z)**-1.5)


def inspect_tree_file(path):
    """Print header + fields of Tree0 so you can verify names/units."""
    with h5py.File(path, "r") as f:
        print("Header attrs:", dict(f["Header"].attrs))
        print("Header datasets:", list(f["Header"].keys()))
        t = f["Tree0"]
        for k in sorted(t.keys()):
            print(f"  {k:30s} {t[k].shape} {t[k].dtype}")

#inspect_tree_file(r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\postprocessing\trees\LHaloTree\trees_sf1_167.4.hdf5")

#look at one tree first:



def read_subhalo_field(snap, sub_id, field):
    sim = r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2"
    
    sim = Path(sim)
    with h5py.File(sim / "postprocessing/offsets" / f"offsets_{snap:03d}.hdf5", "r") as f:
        first = f["FileOffsets/Subhalo"][:]           # first subhalo index in each chunk
    chunk = np.searchsorted(first, sub_id, side="right") - 1
    local = sub_id - first[chunk]
    fn = next((sim / "output" / f"groups_{snap:03d}").glob(f"*.{chunk}.hdf5"))
    with h5py.File(fn, "r") as f:
        return f["Subhalo"][field][local]

def merger_tree(tree,redshifts,id,parameters,snapshots,firstprog,nextprog,subhaloids):
    f0 = parameters.source.f0
    Mseed = parameters.source.M_seed
    p = parameters.source.p_merge
    xi = parameters.source.xi
    #subhalo id and snapshot
    subhaloid = subhaloids[id]
    snap = snapshots[id]
    #merged redshift
    
    z = redshifts[snap]
    #print(z)

    Mh = read_subhalo_field(snap,subhaloid,"SubhaloMass")* 1e10/h
    """idx = np.where((tree_ids == subhaloid) & (tree_snapnum == snap))
    Mh = tree_mass[idx]*1e10/h"""
    
    halo_history = [z,Mh]
    MBH = 0.0
    BH_history = [z,MBH]
    #Recursion depth first
    main_prog = firstprog[id]
    if main_prog != -1:
        #get main progenitor history
        main_history,BH_hist = merger_tree(tree,redshifts,main_prog,parameters,snapshots,firstprog,nextprog,subhaloids)
        z_main = main_history[0]
        halo_history.append(main_history)
        BH_history.append(BH_hist)
        MBH = BH_hist[1]

        #accretion onto main progenitor
        #either seed a BH or grow the BH from the previous redshift bin
        if MBH > 0.0:
            MBH = MBH*np.exp(A * f0 * (cosmic_time(z, parameters)-cosmic_time(z_main, parameters)))

        #get all other merging histories in that snapshot
        next = nextprog[main_prog]
        while next != -1:
        
            history,BH_hist = merger_tree(tree,redshifts,next,parameters,snapshots,firstprog,nextprog,subhaloids)
            halo_history.append(history)
            
            if history[1]/main_history[1] > xi and np.random.random() < p:
                BH_history.append(BH_hist)
                MBH += BH_hist[1]
            next = nextprog[next]
    
    if MBH == 0.0 and Mh > 1e5 and 13 < z<25:
        MBH = Mseed #dayal 150 and no later than z=13
    BH_history[1] = MBH
    return halo_history,BH_history


    

def get_history(last_snapshot,chunkNum,group_num,parameters):

    path = r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\postprocessing\trees\LHaloTree"
    path_main = path + rf"\trees_sf1_{last_snapshot}.{chunkNum}.hdf5"
    #inspect_tree_file(path)
    
    with h5py.File(path_main, "r") as f:
        
        print("total entries in this group:",f["Header"]["TreeNHalos"][group_num])
        #get redshifts descending
        redshifts = np.array((f["Header"]["Redshifts"][()]).tolist())
        #m = redshifts >5
        #print("time:",cosmic_time(redshifts[m],parameters))
        #print((cosmic_time(redshifts[m][:-1],parameters)-cosmic_time(redshifts[m][1:],parameters))/1e6)
        
        ngroups = np.array((f["Header"]["TreeNHalos"][()]).tolist())
        if group_num >= f["Header"].attrs["NtreesPerFile"]:
            group_num = f["Header"].attrs["NtreesPerFile"]-1

        TreeX = f[f"Tree{group_num}"]
        sn   = TreeX["SnapNum"][:]
        fp   = TreeX["FirstProgenitor"][:]
        npg  = TreeX["NextProgenitor"][:]
        fof  = TreeX["FirstHaloInFOFGroup"][:]
        m200 = TreeX["Group_M_Crit200"][:] * 1e10 / h
        subhaloids = TreeX["SubhaloNumber"]
        Mhs = np.zeros((len(subhaloids)))
        for i,id in enumerate(subhaloids):
            Mhs[i]=read_subhalo_field(sn[i],id,"SubhaloMass")* 1e10/h
        print(len(Mhs),Mhs)
        print(maxid := np.argmax(Mhs),Mhs[maxid[0]],sn[maxid[0]])

        halo_history,BH_history = merger_tree(TreeX,redshifts,0,parameters,sn,fp,npg,subhaloids)
        return halo_history,BH_history
        """r = 0
        while r != -1:
            subhaloid = TreeX["SubhaloNumber"][r]
            snap = TreeX["SnapNum"][r]
            print(redshifts[snap])
            Mh = read_subhalo_field(snap,subhaloid,"SubhaloMass")* 1e10/h
            print(Mh)
            r = TreeX["FirstProgenitor"][r]"""
        

def walk_main(history):
    z, m = [], []
    while True:
        z.append(history[0])
        m.append(history[1])
        if len(history) <= 2:        # no progenitor: start of the branch
            break
        history = history[2]         # step to the main progenitor
    return np.array(z), np.array(m)

def plot_merger_tree(whole_history,ax, main_progenitor):
    z,mass = walk_main(whole_history)
    if main_progenitor:
        
        m = whole_history[1] >0.0
        ax.plot(z, mass, lw=1.5, label=f'Main Progenitor',color='blue')
    else:
        m = whole_history[1] >0.0
        ax.plot(z, mass, lw=1.5,ls="--")

    for i in range(2,len(whole_history)):
        if len(whole_history[i]) > 2: #and random()< 0.1:
            plot_merger_tree(whole_history[i],ax, main_progenitor=False)

def walk_loader_main(id,ids,mass,main,snap,redshifts):
    path = r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\postprocessing\trees\LHaloTree"
    path_main = path + rf"\trees_sf1_{167}.{0}.hdf5"
    with h5py.File(path_main, "r") as f:
        redshifts = np.array((f["Header"]["Redshifts"][()]).tolist())
    #ids give the index to the subhalo
    next = main[id]
    main_mass = []
    zs = []
    
    while next != -1:
        main_mass.append(mass[next]*1e10/h)
        zs.append(redshifts[snap[next]])
        next = main[next]
    return main_mass,zs

ntrees = 300000
randomids = [randint(0,len(tree_snapnum)-1) for i in range(ntrees)]
path = r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\postprocessing\trees\LHaloTree"
path_main = path + rf"\trees_sf1_{167}.{4}.hdf5"
with h5py.File(path_main, "r") as f:
    redshifts = np.array((f["Header"]["Redshifts"][()]).tolist())
print(redshifts)
mains = [walk_loader_main(randomids[i],tree_ids,tree_mass,tree_main,tree_snapnum,loader.redshifts) if ((np.abs(redshifts[tree_snapnum[randomids[i]]]-5) < 0.01) and tree_mass[randomids[i]]*1e10/h<1e9) else [0,0] for i in range(ntrees)]

for i in range(ntrees):
    if mains[i] != [0,0]:
        plt.plot(mains[i][1],mains[i][0])
plt.yscale("log")
plt.show()





#plot
fig,ax = plt.subplots(2,1,figsize=(15,7))
colors= ["blue","green","purple","black","yellow"]
start = time()
for f0 in [0.1]:
    parameters.source.f0 = f0
    halo_history,BH_history = get_history(167,4,0,parameters)
    z_main,M_main = walk_main(halo_history)
    print(M_main)
    z_BH, M_BH = walk_main(BH_history)
    #ax[0].plot(z_BH,M_BH,label=f"BH mass xi={}")
    plot_merger_tree(BH_history,ax[0],True)
print((time()-start)/60)
ax[1].plot(z_main,M_main,label=f"halo mass")
ax[1].plot(mains[0][1],mains[0][0])

   
ax[0].set_yscale("log")
ax[0].legend()
ax[0].set_xlim(5,20)
ax[0].set_ylim(1e1,1e7)
ax[1].set_yscale("log")
ax[1].set_xlim(5,20)
ax[1].set_ylim(1e7,1e14)
ax[1].legend()
plt.suptitle("Merger trees with p=0.5 and f0 = 0.1")
plt.show()
print((time()-start)/60)


"""if max(M_BH) == 0.0:
    plt.plot(z_main,M_main,label="halo mass")

plt.plot(z_BH,M_BH,label="Black hole mass")
plt.ylim(1e1,1e9)
plt.yscale("log")
plt.xlim(5,20)
plt.legend()
plt.show()"""

#plot_merger_tree(BH_history,ax[0],True)





#with h5py.File(r"C:\Users\nick\OneDrive\Dokumente\Datasets\Thesan-Dark2\postprocessing\trees\LHaloTree\trees_sf1_167.4.hdf5", "r") as f:
    #sizes = f["Header"]["TreeNHalos"][:]
"""
print("trees in file:", len(sizes))
print("smallest / median / largest:", sizes.min(), np.median(sizes), sizes.max())

# a tree with a few thousand rows, good for timing
candidates = np.where((sizes > 2000) & (sizes < 10000))[0]
print(candidates[:10], sizes[candidates[:10]])"""


