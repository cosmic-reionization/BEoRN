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
from beorn.precomputation.blackholes import black_hole_mass_iterative,dN_dzdxi
from random import random,seed
from scipy.stats import lognorm,norm

rng = np.random.default_rng(42)

h=0.68

#PARAMETERS
parameters = beorn.structs.Parameters()

#cosmological
parameters.cosmology.Om  = 0.31
parameters.cosmology.Ob  = 0.045
parameters.cosmology.Ol  = 0.68
parameters.cosmology.h0  = 0.68

#Simulation parameters
parameters.source.f_st = 0.05
parameters.source.halo_mass_min = 1e4
parameters.source.g1 = 0.49
parameters.source.g2 = -0.61
parameters.source.g3 = 1.4
parameters.source.g4 = 0
parameters.source.Mp = 2.5e11/h
parameters.source.Mt = 1e8

#BH parameters
default_p = 1.0
default_xi = 0.01
default_f0 = 0.1 
default_Mseed = 100

parameters.source.IMBH_factor = 1.0
parameters.source.HMXB_factor = 1.0
parameters.source.p_merge = default_p
parameters.source.xi = default_xi
parameters.source.f0 = default_f0
parameters.source.M_seed = default_Mseed


param = toolscosmo.par('lcdm')
param.code.zmin = 5
param.code.kmax = 50 #500
param.code.Nrbin = 300
param.cosmo.Om = 0.25
param.cosmo.Or = 0.0
param.cosmo.Ob = 0.045
param.cosmo.h0 = 0.73
param.cosmo.ns = 1.0
param.cosmo.As = 2.089e-09 #None #
param.cosmo.s8 = 0.9
param.cosmo.solver = 'toolscosmo' #'astropy'
param.cosmo.weights_only = False
param.mf.dc = 1.686
param.file.ps = 'CLASSemu' #'CLASS' #'CAMB' #
param.file.ps = toolscosmo.calc_Plin(param)

"""fig, ax = plt.subplots(figsize=(10, 7))
ax.plot(zn,Mh[0,0,:],label="BEoRN")
Mtree_sim = merger_trees.MergerTree(Mh_0[0],zn[-1],zn[0],1e6)
Mtree_sim.run()
Mtree_sim.plot_merger_history(ax=ax)
plt.show()"""

A = 2*1e-8

#Cosmological functions
def dtdz(z,parameters):
    return 1/((1+z)*Hubble(z,parameters))
def dzdt(z,parameters):
    return (1+z)*Hubble(z,parameters)

def virial_temperature(Mh,z,parameters):

    return 4.8e-3 * (Mh)**(2/3) * (1+z) * (parameters.cosmology.Om/0.3)**(1/3) * (0.59/0.59)

def Theta_Orbit():
    #samples lognormal 
    log10 = norm(loc=-0.14,scale=0.26).rvs(random_state=rng)
    return 10**log10

def dynamical_time(z,parameters):
    return 0.1 * np.pi /Hubble(z,parameters) #in years

def merging_time(z,M_host,M_sat,parameters):
    return Theta_Orbit() * dynamical_time(z,parameters) * M_host/M_sat * 0.3722 /np.log(M_host/M_sat)

def cosmic_time(z, parameters):
    """Age of the universe at redshift z in yr (flat LCDM, no radiation). Works on arrays."""
    Om = parameters.cosmology.Om
    OL = parameters.cosmology.Ol
    H0_yr = 100.0*parameters.cosmology.h0 / 977.8e9          # km/s/Mpc -> 1/yr
    return 2 / (3 * H0_yr * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * (1 + z)**-1.5)


def get_merger_trees(descendant_halo_masses,redshifts):
    #redshifts in descending order
    trees = []
    for mass in descendant_halo_masses:
        Mtree_sim = merger_trees.MergerTree(mass,redshifts[-1],redshifts[0],mass*1e-7)
        #Mtree_sim = _merger_trees.ParkinsonColeHelly2008(param,mass,redshifts[-1],redshifts[0],mass*1e-6)
        Mtree_sim.run(verbose=False)
        trees.append(Mtree_sim)
    return np.array(trees)

def plot_trees(trees,descendant_halo_masses,redshifts):
    fig,ax = plt.subplots(figsize=(10, 7))
    Mh,Mhdot = mass_accretion(parameters,zn,descendant_halo_masses,np.array([0.5]))

    for i in range(len(descendant_halo_masses)):
        ax.plot(trees[i].main_branch_history['redshift'], trees[i].main_branch_history['mass_msun'], lw=2.5, label=f'Main Progenitor ({descendant_halo_masses[i]:.2e})')
        #ax.plot(trees[i].z_tree, (trees[i].M_tree), lw=2.5, label=f'Main Progenitor ({descendant_halo_masses[i]:.2e})')
        
        ax.plot(redshifts, Mh[i,0,:], lw=2.5, ls='--', label=f'BEoRN ({descendant_halo_masses[i]:.2e})')
        ax.set_yscale('log')
    ax.set_xlabel('Redshift')
    ax.set_ylabel('Halo Mass [M$_\\odot$]')
    ax.legend()
    plt.show()

def black_hole_evolution(tree,f0):
    #Compute the black hole mass evolution along the merger tree
    """z_tree = tree.main_branch_history['redshift']
    Mh_tree = tree.main_branch_history['mass_msun']"""
    z_tree = tree[0]
    Mh_tree = tree[1]
    Mbh_tree = np.full(len(z_tree), 0.0)
    print(z_tree)

    #go from high redshift to low redshift and compute the black hole mass at each bin
    for i in range(len(z_tree)-1,-1,-1):
        
        if i < len(z_tree) - 1 and Mbh_tree[i+1] > 0.0:
            Mbh_tree[i] =  Mbh_tree[i+1]*np.exp(A * f0 * (cosmic_time(z_tree[i], parameters)-cosmic_time(z_tree[i+1], parameters)))
        elif Mbh_tree[i] == 0.0 and Mh_tree[i] > 1e5 and 13 < z_tree[i] < 25:
            Mbh_tree[i] = 100.0 #dayal 150 and no later than z=13
    #print(Mbh_tree)
    return Mbh_tree

def compute_merger_tree(descendant_halo_mass,z_max,z0):
    #calculate main branch
    Mtree_sim = merger_trees.MergerTree(descendant_halo_mass,z0,z_max,np.max([descendant_halo_mass*1e-3,1e7]))
    Mtree_sim.run(verbose=False)

    z_tree = np.array(Mtree_sim.main_branch_history['redshift'].tolist())
    t_tree = cosmic_time(z_tree,parameters)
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
            if M_sub[j] > 1e6:
                subhist = compute_merger_tree(M_sub[j],z_max,z_sub[j])
                whole_history.append(subhist[0])
            else:
                #no BH because lower mass than 10^5
                whole_history.append([z_sub[j], M_sub[j], None])
    
    return whole_history

def compute_merger_tree_and_BH(descendant_halo_mass,z_max,z0,f0,p,xi,Mseed,delay):
     #where f0 is eddington fraction and p is the merger probability

    Mtree_sim = merger_trees.MergerTree(descendant_halo_mass,z0,z_max,np.max([descendant_halo_mass*1e-3,1e7]))
    Mtree_sim.run(verbose=False)
    z_tree = np.array(Mtree_sim.main_branch_history['redshift'].tolist())
    t_tree = cosmic_time(z_tree,parameters)
    Mh_tree = np.array(Mtree_sim.main_branch_history['mass_msun'].tolist()) 
    z_sub = np.array(Mtree_sim.subhalo_history['redshift'].tolist())
    M_sub = np.array(Mtree_sim.subhalo_history['mass_msun'].tolist())
    whole_history = [z_tree, Mh_tree]
    #print("len z_tree", len(z_tree))
    #BH main branch history
    Mbh_tree = np.full(len(z_tree), 0.0)
    Mbh_delay = np.full(len(z_tree), 0.0)
    BH_history = [z_tree, Mbh_tree]
    BH_to_merge = []

    #get the mergers indexes 
    nearest_long = np.abs(z_sub[:, None] - z_tree[None, :]).argmin(axis=1)

    


    #go through the history of the halo from high redshift to low redshift
    for i in range(len(z_tree)-1,-1,-1):

        #either seed a BH or grow the BH from the previous redshift bin
        if i < len(z_tree) - 1 and Mbh_tree[i+1] > 0.0:
            Mbh_tree[i] =  Mbh_tree[i+1]*np.exp(A * f0 * (cosmic_time(z_tree[i], parameters)-cosmic_time(z_tree[i+1], parameters)))
        elif Mbh_tree[i] == 0.0 and Mh_tree[i] > 1e5 and 13 < z_tree[i]<25:
            Mbh_tree[i] = Mseed #dayal 150 and no later than z=13

        
        #for a massive enough subhalo compute the history
        short_idx = np.where(nearest_long == i)[0]

        for j in short_idx:
            if M_sub[j] > 1e6:
                subhist = compute_merger_tree_and_BH(M_sub[j],z_max,z_sub[j],f0,p,xi,Mseed,delay)
                whole_history.append(subhist[0])

                #add BHs from previous not yet merged to delay
                for k in range(len(subhist[2])):
                    time_delay = subhist[2][k][0]
                    delayed_idx = np.argmax(-np.abs(time_delay-t_tree))
                    if delayed_idx == 0:
                        BH_to_merge.append([time_delay,subhist[2][k][1]])
                    else:
                        Mbh_delay[delayed_idx] += subhist[2][k][1]

                #probability to merge
                if M_sub[j]/Mh_tree[i] > xi and random() < p: 
                    BH_history.append(subhist[1])
                    
                    #Mbh_tree[i] += subhist[1][1][0]
                    #add the BH mass to the time where the BH merges no eddington inbetween
                    if delay == 1:
                        timing = time()
                        time_delay = cosmic_time(z_tree[i],parameters)+merging_time(z_tree[i],Mh_tree[i],M_sub[j],parameters)
                        
                        delayed_idx = np.argmax(-np.abs(time_delay-t_tree))
                        if delayed_idx == 0:
                            BH_to_merge.append([time_delay,subhist[1][1][0]])
                        else:
                            Mbh_delay[delayed_idx] += subhist[1][1][0]
                        #print(delayed_idx,i-delayed_idx,len(z_tree))
                    else:
                        Mbh_tree[i] += subhist[1][1][0]
                    #print("this costs:",time()-timing)
            else:
                #no BH because lower mass than 10^5
                whole_history.append([z_sub[j], M_sub[j], None])
        #add masses from mergers, after computing mergers in case instant merge
        Mbh_tree[i] += Mbh_delay[i]
    BH_history[1] = Mbh_tree
    #print(Mbh_tree)
    #print("z_sub",z_sub)
    return whole_history, BH_history, BH_to_merge

def moving_average(x, window=5):
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")

def get_main(hist,parameters):
    Mh = hist[1]
    z = hist[0]
    
    dMh_dt = np.zeros((len(z)))
    dMh_dt[:-1] = (Mh[1:]-Mh[:-1])/(z[:-1]-z[1:])#* dzdt((z[1:]+z[:-1])/2,parameters) 
    dMh_dt[-1] = dMh_dt[-2] 
    
    
    return Mh,moving_average(moving_average(dMh_dt,20),20)

def get_main_BH(BH_hist,parameters):
    MBH = BH_hist[1]
    z = BH_hist[0]
    f0 = parameters.source.f0

    #eddington growth only for xray
    return MBH,A*f0*MBH


def eps_xray_BH(nu_, parameters,Mdot_BH,type):
    """Spectral distribution of X-ray emission per unit BH accretion.
    Args:
        nu_ (float or array): Photon frequency in Hz.
        parameters (Parameters): Model parameters container.

    Returns:
        float or array: Spectral photon emission rate per unit BH accretion.

    Notes:
        The implementation follows Eq. 15 and 16 of Felix's Thesis
    """
    #Hard coded parameters:
    k1 = -0.026
    k2 = 0.278
    c1 = 5.712
    c2 = 17.67
    beta = 0.24
    psi4375 = 0.73
    psi_min = 0.2
    psi_max = 0.84
    f_X = 1
    c_X = parameters.source.xray_normalisation #[erg/s yr/M_sun]
    e_r = 0.1 #radiative efficiency
    al_IMBH = 1.5 #spectral index for IMBH
    al_HMXB = 1.00001 #spectral index for HMXB

    #calculate the obscured fraction of the AGN
    def obsc_fraction(L_X):
        return np.minimum(psi_max,np.maximum(psi_min,psi4375-beta*(np.log10(L_X)-43.75)))
    
    if type == "HMXB":
        sed_xray = al_HMXB
        norm_xray = (1 - sed_xray) / ((parameters.source.energy_max_sed_xray / h_eV_sec) ** (1 - sed_xray) - (parameters.source.energy_min_sed_xray / h_eV_sec) ** ( 1 - sed_xray)) ## [Hz**al-1]
                
        return parameters.source.xray_normalisation / parameters.cosmology.h0  * norm_xray * nu_ ** (-sed_xray)    # [photons/Hz/s/SFR]
                
    elif type == "IMBH":
        L_bol = e_r/(1-e_r)*6.3e25 * 3e10**2 #6.3*10^45 now in erg/s with Mdot in Msun/yr
        L_bol *= Mdot_BH #Mdot_BH is in Msun/yr
        #print("bol:",L_bol)

        K_X = np.full_like(L_bol,1.0)
        mask = L_bol > 0.0
        K_X[mask] = c1*(L_bol[mask]/(1e10*3.828e33))**k1 + c2*(L_bol[mask]/(1e10*3.828e33))**k2
        #print(L_bol[mask]/(1e10*3.828e33))
        #print("K_X",K_X)
        L_X = L_bol/K_X
        #print("L_X",np.log10(L_X))
        
        psi = obsc_fraction(L_X)
        #print(psi)
        #normalize for each redshift
        #Norm = 1.0/trapezoid(nu_**(-al_IMBH),nu_,axis=0)
        nu1, nu2 = 0.5e3/h_eV_sec, 2e3/h_eV_sec   # 0.5–2 keV in Hz
        a = al_IMBH
        Norm = 1.0/np.log(nu2/nu1) if a == 1.0 else (1 - a)/(nu2**(1 - a) - nu1**(1 - a))
        #print((e_r*3e10**2)/(K_X * h_eV_sec/eV_per_erg * nu_) * (1-psi) * A * nu_**(-al_IMBH) * 6.3e25)
        return (e_r*3e10**2/(1-e_r))/(K_X ) * (1-psi) * Norm * nu_**(-al_IMBH) * 6.3e25

def eps_xray(nu):
    cX = 10**(40.5)


def Black_hole_history(history,f0,p):
    #calculates the black hole mass history along the merger tree
    M_BH = np.zeros_like(history[0]) #z_tree

    return M_BH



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
"""Mh_0 = np.logspace(9, 13, 1)
trees = get_merger_trees(Mh_0,zn)"""
"""Mtree_sim = _merger_trees.ParkinsonColeHelly2008(param,M_res= 1e6)
Mtree_sim.run(Mh_0[-1],zn[-1],zn[0])
trees = [Mtree_sim]"""

"""f0s = [0.0,0.1,0.3,0.5,1.0]
for f0 in f0s:
    Mbh = black_hole_evolution(trees[0],f0)
    plt.plot(trees[0].main_branch_history['redshift'], Mbh, label=f"f0={f0}")

plt.legend()
plt.yscale("log")
plt.show()
zn = np.linspace(25,5,41)
BH = np.zeros_like(zn)
BH[0] = 100.0
for i in range(1,len(zn)):  
    BH[i] = BH[i-1]*np.exp(A*1.0*(cosmic_time(zn[i], parameters)-cosmic_time(zn[i-1], parameters)))#dtdz((zn[i]+zn[i-1])/2,parameters)*(zn[i-1]-zn[i])
plt.plot(zn,BH,label="Analytical")
plt.yscale("log")
plt.show()

plot_trees(trees, Mh_0, zn)"""

#LAST PLOTTED
"""zn = np.linspace(25,5,41)
target_halo_mass = 1e11
N = 5
Mh0s = np.logspace(10,14,N)
start = time()
fig,ax = plt.subplots(1,2)
colors = ["green","blue","red","black","purple"]
for i in range(N):
    print(time()-start)
    Mtree_sim = merger_trees.MergerTree(Mh0s[i],5,25,Mh0s[i]*1e-5)
    Mtree_sim.run(verbose=False)
    z_tree = np.array(Mtree_sim.main_branch_history['redshift'].tolist())
    #t_tree = cosmic_time(z_tree,parameters)
    Mh_tree = np.array(Mtree_sim.main_branch_history['mass_msun'].tolist()) 
    Mh,Mhdot = get_main([z_tree,Mh_tree],parameters)
    al_z = Mhdot/Mh
    dx = np.gradient(z_tree)
    al_mean = np.average(al_z,weights=dx)
    ax[0].plot(z_tree,al_z,color=colors[i])
    ax[0].axhline(al_mean,color=colors[i],ls="--")
    ax[1].plot(z_tree,Mh,color=colors[i])
    Mh_beorn,_ = mass_accretion(parameters,z_tree,np.array([Mh0s[i]]),np.array([al_mean]))
    
    ax[1].plot(z_tree,Mh_beorn[0,0,:],ls="--",color=colors[i])


ax[0].set_yscale("log")
ax[1].set_yscale("log")
plt.show()"""

    


"""start_time = time()
hist = compute_merger_tree_and_BH(target_halo_mass,25,zn[-1],f0,p,xi)
print("Time taken to compute merger tree and BH history:", (time() - start_time) / 60, "minutes")
fig,ax = plt.subplots(1,2,figsize=(15, 7))
ax[0].set_yscale('log')
ax[1].set_yscale('log')

plot_merger_tree(hist[0],ax[0], main_progenitor=True)
"""


"""BH = black_hole_evolution(hist[0],0.1)
plt.plot(hist[1][0],BH)
plt.show()
"""
"""

#plot_merger_tree(hist[1],ax[1], main_progenitor=True)
parameters.source.f0 = f0
parameters.source.p_merge = p
parameters.source.xi = xi
Mh_0s = np.logspace(9,11,21)
MBH,MBHdot,Mh_fakhouri = black_hole_mass_iterative(zn,Mh_0s,parameters)
print("Mblack hole is",MBH[0,:])
ax[1].plot(zn,MBH[0,:],label="previous",color='red')
ax[0].legend()
ax[1].legend()
ax[0].set_xlabel('Redshift')
ax[1].set_xlabel('Redshift')
ax[0].set_ylabel('[M$_\\odot$]')
ax[1].set_ylabel('[M$_\\odot$]')
ax[0].set_title('Halo Merger Tree')
ax[1].set_title('Black Hole Merger Tree')
plt.show()


plt.plot(hist[1][0],hist[1][1],label="BH mass")
plt.plot(hist[0][0],hist[0][1],label="Halo mass")

plt.yscale("log")
plt.ylabel("Mass [M$_\\odot$]")
plt.xlabel("Redshift")
Mh,Mhdot = mass_accretion(parameters,zn,np.array([target_halo_mass]),np.array([0.5]))
plt.plot(zn,Mh[0,0,:],label="BEoRN")

plt.plot(zn,Mh_fakhouri[0,:],label="fakhouri")
plt.legend()
plt.show()"""
"""M_host = 1e11
M_sat = np.logspace(9,13,1000)
z = 10
N = 10000
colors = ["red","blue","green","black"]
for i,host_m in enumerate([1e11,1e12,1e13]):
    val = [merging_time(z,host_m,M_sat,parameters)/1e6 for i in range(N)]
    timetomerge = np.mean(val,axis=0)

    std = np.std(val,axis=0)


    plt.plot(M_sat,timetomerge,label=f"Host Mass 10^{np.log10(host_m)}",color=colors[i])

    plt.fill_between(M_sat,timetomerge-std,timetomerge+std,color=colors[i], alpha=0.3)

plt.ylabel("t in Myr")
plt.yscale("log")
plt.xscale("log")
plt.title("Merging Timescape(Lacey&cole) for z=10")
plt.legend()
plt.show()
for i,z in enumerate([5,10,15,20]):
    val = [merging_time(z,1e12,M_sat,parameters)/1e6 for i in range(N)]
    timetomerge = np.mean(val,axis=0)

    std = np.std(val,axis=0)


    plt.plot(M_sat,timetomerge,label=f"z={z}",color=colors[i])

    #plt.fill_between(M_sat,timetomerge-std,timetomerge+std,color=colors[i], alpha=0.3)

plt.ylabel("t in Myr")
plt.yscale("log")
plt.xscale("log")
plt.title("Merging Timescape(Lacey&cole) for M_host=1e12")
plt.legend()
plt.show()"""



"""Mh_0s = np.logspace(9,np.log10(target_halo_mass),41)
colors = ["red","purple","blue","green","yellow","black"]
histories = []
analytical = []
start = time()
fig,ax = plt.subplots(1,2)
for i,y in enumerate([0,1]):
    print("currently at f0=",y)
    np.random.seed(42) 
    rng = np.random.default_rng(42)
    seed(42)
    hist = compute_merger_tree_and_BH(target_halo_mass,25,zn[-1],parameters.source.f0,parameters.source.p_merge,parameters.source.xi,y)
    #ax[1].plot(hist[0][0],hist[0][1],label=f"Halo Merger tree(for {y} delay)",color=colors[i])
    ax[0].plot(hist[1][0],hist[1][1],label=f"BH Merger tree(for {y} delay)",color=colors[i])
    #plot_merger_tree(hist[1],ax[i],True,f"{y} delay")
    MBH,MBHdot,Mh_fakhouri = black_hole_mass_iterative(zn,Mh_0s,parameters)
    ax[0].plot(zn,MBH[0,:],label=f"analytical",color=colors[0],ls="--")
    print(MBH[0,:])
    ax[1].plot(hist[1][0],get_main(hist[1],parameters)[1],color=colors[i],label=f"BH growth(for {y} delay)")

    ax[0].legend()
    ax[0].set_yscale("log")
    ax[0].set_ylabel("$M_\\odot$")
    ax[0].set_xlabel("z")
    ax[1].legend()
    ax[1].set_yscale("log")
    ax[1].set_ylabel("$M_\\odot/yr$")
    ax[1].set_xlabel("z")
    #ax[i].set_ylim(1e2,1e11)
print((time()-start)/60)
plt.suptitle(f"Comparison for same seeding with p={parameters.source.p_merge},xi={parameters.source.xi}")
plt.show()
"""
#LAST PLOTTED
"""def integrate(nu,y):

    return trapezoid(y,nu,axis = 0)

z_common = np.linspace(25,5,500)

def on_grid(z, y):
    order = np.argsort(z)                    # np.interp needs increasing x
    return np.interp(z_common, z[order], y[order], left=np.nan, right=np.nan)

redshift= 10
target_halo_mass = 1e11

f0_list = [0.0,0.1,0.3,0.5]
f0, p_merge, xi = 0.1,0.5, 0.01
n_runs  = 5
n_f0    = len(f0_list)

def compute(target_halo_mass,seed_):
    
    z = None
    def BH_evol(f0, p, xi,Mseed):
        nonlocal z                                   # otherwise z stays 0 in compute()
        np.random.seed(seed_)      # same tree for every f0 in this run
        seed(seed_)         # in case the tree code uses Python's random
        start = time()
        halo_hist, BH_hist, _ = compute_merger_tree_and_BH(target_halo_mass, 25, 5, f0, p, xi,Mseed, 0)
        print(f"seed={seed_}, Mseed={Mseed}: compute tree: {(time()-start)/60:.2f} min")
        parameters.source.f0 = f0

        z = halo_hist[0]
        MBH, MBHdot = get_main_BH(BH_hist, parameters)
        Mh, Mh_dot  = get_main(halo_hist, parameters)
        # grid each tree on its own redshifts
        return [on_grid(z, x) for x in (MBH, MBHdot, Mh, Mh_dot)]

    out = []
    for f0 in f0_list:
        out.extend(BH_evol(f0, p_merge, xi,100))

    beorn_halo, beorn_halo_dot = mass_accretion(parameters, z, np.array([target_halo_mass]), np.array([0.5]))
    beorn = [on_grid(z, beorn_halo[0, 0, :]), on_grid(z, beorn_halo_dot[0, 0, :])]
    return beorn + out

everything = np.array([compute(target_halo_mass,seed) for seed in range(n_runs)])   # (n_runs, 2 + 4*n_f0, n_z)

beorn_halo, beorn_halo_dot = np.nanmean(everything[:, :2, :], axis=0)
# trees[run, f0, q, z] with q = 0:MBH, 1:MBHdot, 2:Mh, 3:Mh_dot
trees = everything[:, 2:, :].reshape(n_runs, n_f0, 4, -1)

Emin = parameters.source.energy_cutoff_min_xray
Emax = parameters.source.energy_cutoff_max_xray
nu_min = Emin / h_eV_sec
nu_max = Emax / h_eV_sec
nu = np.linspace(nu_min, nu_max, 100)
nu_ = nu[:, None] * (1 + z_common)[None, :] / (1 + z_common)[None, :]

fb = parameters.cosmology.Ob / parameters.cosmology.Om

def L_BH(MBHdot):
    return integrate(nu_, eps_xray_BH(nu_, parameters, MBHdot, "IMBH") * MBHdot)

def L_halo(Mh, Mh_dot):
    return integrate(nu_, Mh_dot * fb * f_star_Halo(parameters, Mh)
                          * eps_xray_BH(nu_, parameters, Mh_dot, "HMXB"))

# (n_runs, n_f0, n_z)
L_BH_runs   = np.array([[L_BH(trees[r, k, 1])                for k in range(n_f0)] for r in range(n_runs)])
L_halo_runs = np.array([[L_halo(trees[r, k, 2], trees[r, k, 3]) for k in range(n_f0)] for r in range(n_runs)])

L_tot_beorn = integrate(nu_, fb * beorn_halo_dot * f_star_Halo(parameters, beorn_halo)
                             * eps_xray_BH(nu_, parameters, beorn_halo_dot, "HMXB"))

def plot_band(ax, x, runs, label=None, color=None, ls="-", alpha=0.2, min_runs=None):
    runs = np.asarray(runs, dtype=float)
    n = np.sum(np.isfinite(runs), axis=0)
    med = np.nanmedian(runs, axis=0)
    lo, hi = np.nanpercentile(runs, [16, 84], axis=0)
    if min_runs is not None:
        mask = n < min_runs
        med[mask] = lo[mask] = hi[mask] = np.nan
    line, = ax.plot(x, med, label=label, color=color, ls=ls)
    ax.fill_between(x, lo, hi, color=line.get_color(), alpha=alpha, lw=0)
    return line

fig, ax = plt.subplots(1, 2, sharex=True, figsize=(11, 4.5))

# Halo doesn't depend on f0 -> pool all f0 trees into one band
plot_band(ax[0], z_common, L_halo_runs.reshape(-1, L_halo_runs.shape[-1]), label="halo", color="k")
plot_band(ax[1], z_common, trees[:, :, 3, :].reshape(-1, trees.shape[-1]), color="k")   # Mh_dot

for k, f0 in enumerate(f0_list):
    c = f"C{k}"
    plot_band(ax[0], z_common, L_BH_runs[:, k, :], label=f"BH, Mseed={f0}", color=c, ls="--")
    plot_band(ax[1], z_common, trees[:, k, 1, :], color=c, ls="--")                      # MBHdot

ax[0].plot(z_common, L_tot_beorn, label="beorn", color="red",ls=":")
ax[1].plot(z_common, beorn_halo_dot, color="red",ls=":")

ax[0].set_yscale("log"); ax[0].set_ylabel("$L_{tot}$ [erg/s]")
ax[1].set_yscale("log"); ax[1].set_ylabel(r"$\dot M$ [$M_\odot$/yr]")
for a in ax:
    a.set_xlabel("z")
ax[0].legend(fontsize=8)

plt.suptitle(f"Mh={target_halo_mass:.2e}, p={p_merge:.2f}, f0={f0:.2f}, xi={xi:.2f}")
plt.tight_layout()
plt.show()"""
"""for n in [0,30,80,-1]:
    plt.plot(BH_hist[0],L_tot_BH[n],label=f"E={nu_[n,0]*h_eV_sec:.2f}keV")
    plt.plot(BH_hist[0],L_tot_beorn[n],label=f"Beorn:E={nu_[n,0]*h_eV_sec:.2f}keV",ls="--")

plt.legend()
plt.yscale("log")
plt.show()"""


    
