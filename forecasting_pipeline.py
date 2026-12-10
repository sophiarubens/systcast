import numpy as np

from matplotlib import pyplot as plt
from matplotlib import gridspec
import matplotlib.colors as mcolors
from matplotlib.colors import LogNorm,TwoSlopeNorm,SymLogNorm ,CenteredNorm 

from scipy.fft import fftshift,ifftshift,fftfreq, fftn, irfftn, set_workers
from scipy.integrate import quad
from scipy.interpolate import RegularGridInterpolator as RGI
from scipy.interpolate import griddata as gd
from scipy.signal import fftconvolve
from scipy.stats import binned_statistic_dd

import camb

from astropy.cosmology import Planck18
from astropy.cosmology.units import littleh
from astropy import constants as const
from astropy.units import Quantity
from astropy import units as u
from py21cmsense import GaussianBeam, Observatory, Observation, PowerSpectrum

import cmasher
import inspect
import json
import pandas as pd
from pathlib import Path
import pygtc
import time
from tqdm import tqdm

set_workers(6)

# cosmological. all are Planck18, whether they come from astropy or not
H0=Planck18.H0
h=H0/100
Omegam=Planck18.Om0
Omegamh2=Omegam*h**2
Omegab=Planck18.Ob0
Omegabh2=Omegab*h**2
Omegach2=0.12011
OmegaLambda=0.6842
Omegak=0
Omegar=1-OmegaLambda-Omegam-Omegak
ln1010AS=3.0448
AS=np.exp(ln1010AS)/10**10
ns=0.96605
w=-1
Omegamh2=Omegam*h**2
pars_fidu=    [ H0,    Omegabh2,      Omegamh2,      AS,           ns,    w] # suitable for getting matter power spec
parnames_fidu=["H_0", "Omega_b h^2", "Omega_c h^2", "10^9 * A_S", "n_s", "w"]

pars_forecast=    [ H0,    Omegabh2,      Omegach2,      w  ] # expect a 21-cm experiment to provide insight into these
parnames_forecast=["H_0", "Omega_b h^2", "Omega_c h^2", "w"]

dpar_default=1e-3*np.ones(len(pars_fidu))
dpar_default[3]*=1e-9

# physical
nu_HI_z0=1420.405751768*u.MHz
c=const.c

# mathematical
pi=np.pi
twopi=2.*pi

# numerical
eps=1e-15
flat_enough=pi/4

# CHORD
N_NS_full=24
N_EW_full=22
b_NS=8.5*u.m
b_EW=6.3*u.m
b_max_CHORD=np.sqrt((N_NS_full*b_NS)**2+(N_EW_full*b_EW)**2)*u.m
DRAO_lat=49.320791*pi/180.*u.rad # Google Maps satellite view, eyeballing what looks like the middle of the CHORD site: 49.320791, -119.621842 (bc considering drift-scan CHIME-like "pointing at zenith" mode, same as dec)
D=6.*u.m
CHORD_channel_width_MHz=0.1953125*u.MHz
def_observing_dec=DRAO_lat
def_offset=-1.75*pi/180. # for this placeholder state where I build up the CHORD layout using rotation matrices instead of actual measurements... probably talk to Mohammad, Gordon, the Brians, Tayron, or Dallas or someone if I care to make this more accurate...
def_evolution_threshold=1/15 # HERA 1/15 was made up—for round number appeal, probably
                             # 1/15 is turn this down for a computationally less intense substitute if keeping the channel width the same
def_PA_N_grid_pix=256
integration_s=10*u.s
hrs_per_night=8*u.hr # borrowed from Debanjan / 21cmSense
# N_nights=100 # also borrowed from Debanjan / 21cmSense
N_nights=1
def_N_timesteps=1
CHORD_antenna_mask=np.ones((24,22),dtype="bool")
CHORD_antenna_mask[   0 ,   0  ]=False # NW corner observatory access road gap
CHORD_antenna_mask[   6 ,  10  ]=False # N receiver hut
CHORD_antenna_mask[  17 ,  10  ]=False # S receiver hut
CHORD_antenna_mask[ - 6:, - 2: ]=False # SE corner too steep for antennas
CHORD_antenna_mask[  17 , - 1  ]=False # extra antenna missing from SE corner

CHORD_antenna_mask_1d=np.reshape(CHORD_antenna_mask, (N_NS_full*N_EW_full,))

# side calculations
def get_padding(n): # avoid edge effects in a convolution
    padding=n-1
    padding_lo=int(np.ceil(padding / 2))
    padding_hi=padding-padding_lo
    return padding_lo,padding_hi
def extrapolation_warning(regime,want,have):
    print("WARNING: if extrapolation is permitted during interpolation, it will be conducted for {:15s} (want {:9.4}, have{:9.4})".format(regime,want,have))
def comoving_dist_arg(z,Omegam=Omegam,OmegaLambda=OmegaLambda): # this is 1/ E(z)
    return 1/np.sqrt(Omegam*(1+z)**3+OmegaLambda)
def comoving_distance(z=0.5,H0=H0,Omegam=Omegam,OmegaLambda=OmegaLambda):
    integral,_=quad(comoving_dist_arg,0,z,args=(Omegam,OmegaLambda,))
    return (c.value*integral)/(H0.value*1000)*u.Mpc
def discretize_LoS(freq_lo, freq_hi, freq_delta, rest_freq=nu_HI_z0):
    freq_hi=freq_hi.to(freq_delta.unit)
    freq_lo=freq_lo.to(freq_delta.unit)
    freqs_descending=np.arange(freq_hi.value,freq_lo.value,-freq_delta.value)*freq_delta.unit
    Nz=len(freqs_descending)
    redshifts_ascending=rest_freq.to(freqs_descending.unit)/freqs_descending-1
    comoving_absolute=np.asarray([comoving_distance(redshift).value for redshift in redshifts_ascending])*u.Mpc # the Mpc are built into comoving_distance but I have to strip them for list comprehension purposes
    comoving_ext=comoving_absolute[-1]-comoving_absolute[0]
    freq_mid=(freq_hi+freq_lo)/2
    redshift_ctr=rest_freq/freq_mid-1
    comoving_ctr=comoving_distance(redshift_ctr) # seems like a superfluous call, but this is to establish consistency with the box ecosystem. the old way was not robust against there being an even vs. odd number of voxels along the LoS. another fix could've been to fftfreq-ify these channels, but that is lowkey super overengineered because these are CST channels and the the box I form here never gets Fourier operated on until a bunch of interpolation and postprocessing down the line
    comoving_centred=comoving_absolute-comoving_ctr
    flat_sky_centred=comoving_ext*fftshift(fftfreq(Nz))
    flat_sky_absolute=flat_sky_centred+comoving_ctr

    return freqs_descending, \
           Nz, comoving_ext, comoving_ctr, \
           redshifts_ascending, \
           comoving_absolute, comoving_centred, \
           flat_sky_absolute, flat_sky_centred

# typical trivial conversions
def freq2z(nu_rest,nu_obs):
    nu_obs=nu_obs.to(nu_rest.unit)
    return nu_rest.value/nu_obs.value-1.
def z2freq(nu_rest=600.*u.MHz,z=nu_HI_z0/(600*u.MHz)-1.):
    return nu_rest/(z+1)

# Fourier space
def kpar(nu_ctr=600*u.MHz,chan_width=CHORD_channel_width_MHz,N_chan=300,H0=H0): # not pure cosmo. relies on LoS details of survey
    prefac=1e3*twopi*H0.value*nu_HI_z0.value/c.value # 1e3 to account for units of H0/c ... assumes nu_HI_z0 and chan_width have the same units
    z_ctr=freq2z(nu_HI_z0,nu_ctr)
    Ez=1/comoving_dist_arg(z_ctr)
    zterm=Ez/((1+z_ctr)**2*chan_width.value)
    kparmax=prefac*zterm
    kparmin=kparmax/N_chan
    Delta_kpar=kparmin
    kpar_bins=np.arange(kparmin,kparmax+Delta_kpar,Delta_kpar)/u.Mpc # units by construction
    return kpar_bins # evaluating at the z of the central freq of the survey (trusting slow variation...)
def kperp(nu_ctr=600.*u.MHz,bmin=6.*u.m,bmax=500.*u.m): # not pure cosmo. relies on sky plane details of survey
    Dc=comoving_distance(freq2z(nu_HI_z0,nu_ctr)) # evaluating at the z of the central freq of the survey (rely on slow variation = not worth reevaluating at each freq, as usual)
    prefac=twopi*nu_HI_z0.value*1e6/(c.value*Dc.value)
    kperpmin=prefac*bmin.value
    kperpmax=prefac*bmax.value
    Delta_kperp=kperpmin
    kperp_bins=np.arange(kperpmin,kperpmax+Delta_kperp,Delta_kperp)/u.Mpc # units by construction
    return kperp_bins
def wedge_kpar(nu_ctr,kperp,H0=H0,nu_rest=nu_HI_z0): # for some kperps of interest, which kparallels will the interferometer smear the wedge up to?
    nu_rest=nu_rest.to(nu_ctr.unit)
    z=freq2z(nu_rest,nu_ctr)
    E=1/comoving_dist_arg(z)
    Dc=comoving_distance(z)
    prefac=(H0*Dc*E).decompose()/(c*(1+z))
    return prefac*kperp
def calc_b_HI(z):
    return 1.489 +0.460*(z-1) -0.118*(z-1)**2 +0.0678*(z-1)**3 -0.0128*(z-1)**4 +0.0009*(z-1)**5 # https://arxiv.org/abs/1804.09180 # Villaescusa-Navarro 2018. Widely accepted, but CHIME disagrees. CHIME is just one data point, but CHORD will probably be doing early science at similarly nonlinear scales
def Blackman_Harris_safe_for_FFT(N): # !!centre-origin!! apodization function
    a0,a1,a2,a3=0.35875,0.48829,0.14128,0.01168 # choice of apodization function following the EoR analysis tradition
                                                # these values are from the MATLAB (!) docs https://www.mathworks.com/help/signal/ref/blackmanharris.html
    n=np.arange(N)
    w= a0 \
      -a1*np.cos(twopi*n/N) \
      +a2*np.cos(4.*pi*n/N) \
      -a3*np.cos(6.*pi*n/N)
    return w
def comprehensive_slice_figure(box,                      # 3D box to plot slices of
                               norm=None,                # norm of the colour scale
                               name="placeholder.png",   # name of the output figure
                               title="",                 # title of the figure
                               dpi=750,                  # resolution of the output figure
                               fracs=[0,1e-5,1/3,1/2,1], # fractions along each axis at which to slice the box
                               exts=None,                # [[xlo, xhi], [ylo, yhi], [lzo, zhi]] for non-index axis labels
                               cmap=None                 # colour map for the imshow
                               ):
    box_shape=box.shape
    assert len(box_shape)==3, "this plotting function requires a 3D box"
    Nx,Ny,Nz=box_shape
    _,axs=plt.subplots(len(fracs),3,layout="constrained",figsize=(8,15))
    axs[0,0].set_title("x index 0/"+str(Nx-1))
    axs[0,1].set_title("y index 0/"+str(Ny-1))
    axs[0,2].set_title("z index 0/"+str(Nz-1))
    if exts is not None:
        xext_vals,yext_vals,zext_vals=exts
        if isinstance(xext_vals[0],Quantity):
            xext_vals=[val.value for val in xext_vals]
            yext_vals=[val.value for val in yext_vals]
            zext_vals=[val.value for val in zext_vals]
        xyext=np.concatenate((xext_vals,np.flip(yext_vals))) # supposed to be min0,max0,max1,min1
        xzext=np.concatenate((xext_vals,np.flip(zext_vals)))
        yzext=np.concatenate((yext_vals,np.flip(zext_vals)))
        axis_label_suffix="val"
    else:
        xyext=None
        xzext=None
        yzext=None
        axis_label_suffix="idx"
    for i,frac in enumerate(fracs):
        x_idx=int(frac*Nx)
        y_idx=int(frac*Ny)
        z_idx=int(frac*Nz)
        if frac==1:
            x_idx-=1
            y_idx-=1
            z_idx-=1
        elif frac==1e-5:
            x_idx=1
            y_idx=1
            z_idx=1
        if i>0:
            axs[i,0].set_title(str(x_idx)+"/"+str(Nx-1))
            axs[i,1].set_title(str(y_idx)+"/"+str(Ny-1))
            axs[i,2].set_title(str(z_idx )+"/"+str(Nz-1))

        sl0=box[x_idx,:,:]
        img=axs[i,0].imshow(sl0.T,origin="lower",
                            extent=yzext,
                            norm=norm,cmap=cmap)
        plt.colorbar(img,ax=axs[i,0])
        axs[i,0].set_xlabel("y "+axis_label_suffix)
        axs[i,0].set_ylabel("z "+axis_label_suffix)

        sl1=box[:,y_idx,:]
        img=axs[i,1].imshow(sl1.T,origin="lower",
                            extent=xzext,
                            norm=norm,cmap=cmap)
        plt.colorbar(img,ax=axs[i,1])
        axs[i,1].set_xlabel("x "+axis_label_suffix)
        axs[i,1].set_ylabel("z "+axis_label_suffix)

        sl2=box[:,:,z_idx]
        img=axs[i,2].imshow(sl2.T,origin="lower",
                            extent=xyext,
                            norm=norm,cmap=cmap)
        plt.colorbar(img,ax=axs[i,2])
        axs[i,2].set_xlabel("x "+axis_label_suffix)
        axs[i,2].set_ylabel("y "+axis_label_suffix)
    plt.suptitle(title)
    plt.savefig(name, dpi=dpi)
    plt.close()
def fftconvolve_perp(kernel, map, area_element): # assumes centre-origin arrays are passed; also returns centre-origin arrays
    # TODO: fix this: assumes 3D boxes and would freeze up for lower-dimensional boxes; not a practical obstacle because I never try to apply a beam box to a FG slice or similar
    kernel_corner_origin=ifftshift(kernel, axes=(0,1))
    pad_lo_xy,pad_hi_xy=get_padding(map.shape[0])
    padded_kernel_corner_origin=np.pad(kernel_corner_origin,
                                       ((pad_lo_xy,pad_hi_xy),(pad_lo_xy,pad_hi_xy),(0,0),),
                                       "wrap")
    map_corner_origin=ifftshift(map, axes=(0,1))
    convolution_corner_origin=fftconvolve(padded_kernel_corner_origin, map_corner_origin*area_element,
                                          mode="valid",axes=[0,1])

    convolution=fftshift(convolution_corner_origin)
    return convolution

# main computations
"""
this class helps compute contaminant power and cosmological parameter biases
using a Fisher-based formalism and numerical windowing for power beams with  
assorted properties and systematics.
"""

class beam_effects(object):
    def __init__(self,
                 # SCIENCE
                 # the observation
                 bmin:float=b_EW,bmax:float=b_max_CHORD,                          # max and min baselines of the array
                 nu_ctr:float=600.*u.MHz,                                         # central freq of survey
                 delta_nu:float=CHORD_channel_width_MHz,                          # channel width
                 evolution_threshold:float=def_evolution_threshold, # how close to coeval is close enough? \Delta z/z
                 transverse_half_angle=flat_enough,
                 
                 # parameters of per-antenna systematic–aware beam synthesis
                 ioname:str="placeholder",          # unique identifier for saving files and figures related to the uv coverage of this scenario
                 antenna_distribution:str="random", # random, column, corner, or frame distribution of fiducial beam types?
                 array_version:str="full",          # full or pathfinder CHORD?

                 # beam config
                 CST_lo=0.580*u.GHz,CST_hi=0.620*u.GHz,                                     # low and high frequencies of the CST simulation band (GHz !!!!!!!!!!not MHz)
                 CST_deltanu=0.2*u.MHz,                                            # frequency spacing of CST simulations (MHz)
                 beam_sim_directory="",                                     # directory to import CST simulations from 
                 f_mid1:str="pol1/f_",f_mid2:str="pol1/f_",                   # middle part of CST file names... should include something distinguish the two polarizations (not enforced)
                 f_tail:str="_GHz.txt",                                       # trailing part of CST file names 
                 CST_f_head_fidu:str="fiducial/",CST_f_head_syst:str="syst/", # start of CST file names for different beam types (see Memo I for terminology description)
                 pointing_errors=[0.,0.,0.],                                  # subject the real and thgt beams to pointing errors 

                 # FORECASTING
                 pars_set_cosmo:np.ndarray=pars_fidu,          # cosmo params to condition CAMB calls
                 pars_forecast:np.ndarray=pars_fidu,           # cosmo params of interest for a forecast
                 pars_forecast_names:np.ndarray=parnames_fidu, # >>>>> coming soon: support for derived parameters <<<<<
                 P_fid_for_cont_pwr=None,                      # fiducial power spectrum to use in Monte Carlo... typical choice for forecasting is CAMB (enforced default); some analyses may favour, for example, a flat spectrum
                 k_idx_for_window:int=0,                       # examine contaminant power or window functions?
                 wedge_cut:bool=False,                         # excise info from voxels inside the foreground wedge?
                 layer_foregrounds:bool=True,                  # add synchrotron and FF foregrounds on top of cosmo + beam data?

                 # NUMERICAL 
                 N_theory_k:int=4096,                 # how many points in the cosmo power spectrum?
                 dpar=None,                           # initial guess for numerical partial derivative step size
                 init_and_box_tol:float=0.05,         # how much wider to make the config space extent of the brightness temp boxes compared to the survey box (numerical insurance factor...)
                 CAMB_tol:float=0.05,                 # same thing but for the CAMB call (if you make a sensible choice here, you will never have to extrapolate the cosmo spectrum to get info about a part of k-space you're interested in)
                 frac_tol_conv:float=0.1,             # fraction (not percent) convergence for Monte Carlo ensemble -> used to determine the number of necessary realizations
                 seed=None,                           # specify a seed if you want replicable RNG behaviour
                 ftol_deriv:float=1e-16,              # this numerical tolerance factor * the function you are trying to differentiate gives a pointwise comparison for whether the derivative computation is accurate enough with the current step size
                 maxiter:int=5,                       # maximum number of times the partial derivative computation can recurse with an updated step size estimate
                 Npix:int=def_PA_N_grid_pix, # number of pixels per side of gridded uv plane
                 LoS_apo=False,transverse_apo=False,   # apply apodization along the line of sight or transverse directions?
                 N_timesteps=def_N_timesteps, N_hrs=hrs_per_night,

                 # CONVENIENCE
                 heavy_beam_recalc:bool=True,         # save time by using pre-saved beams?
                 ):   
                
        # forecasting considerations
        self.seed=seed
        self.pars_set_cosmo=pars_set_cosmo
        self.N_pars_set_cosmo=len(pars_set_cosmo)
        self.pars_forecast=pars_forecast
        self.N_pars_forecast=len(pars_forecast)
        self.N_theory_k=N_theory_k
        self.dpar=dpar
        self.wedge_cut=wedge_cut
        nu_ctr=nu_ctr.to(u.MHz)
        self.nu_ctr=nu_ctr
        self.Deltanu=delta_nu
        self.bandwidth=nu_ctr*evolution_threshold
        self.z_ctr=freq2z(nu_HI_z0,nu_ctr)
        self.nu_lo=self.nu_ctr-self.bandwidth/2.
        self.z_hi=freq2z(nu_HI_z0,self.nu_lo)
        self.Dc_hi=comoving_distance(self.z_hi)
        self.nu_hi=self.nu_ctr+self.bandwidth/2.
        self.z_lo=freq2z(nu_HI_z0,self.nu_hi)
        self.Dc_lo=comoving_distance(self.z_lo)
        self.deltaz=self.z_hi-self.z_lo
        self.comoving_mid=comoving_distance(self.z_ctr)
        self.layer_foregrounds=layer_foregrounds
        self.b_NS=b_NS
        self.b_EW=b_EW
        if array_version=="full":
            N_ant=512
            self.N_NS=N_NS_full
            self.N_EW=N_EW_full
        elif array_version=="pathfinder":
            N_ant=64
            self.N_NS=N_NS_full//2
            self.N_EW=N_EW_full//2
        else:
            raise ValueError("unknown array version")
        N_ant=N_ant
        
        # cylindrically binned survey k-modes and box considerations
        _, \
        self.Nchan, self.synth_comoving_extent, _, \
        _, \
        _, _, \
        _, _ = discretize_LoS(self.nu_lo, self.nu_hi, delta_nu) # last one was P S F_flat_sky_comoving_centred

        kpar_surv=kpar(self.nu_ctr,self.Deltanu,self.Nchan) # not used for cosmo_stats calculations, but convenient to keep around for forecasting
        self.kpar_surv=kpar_surv
        kparmin_surv=kpar_surv[0]
        kparmax_surv=kpar_surv[-1]
        self.kpar_surv=kpar_surv
        self.kparmin_surv=kparmin_surv
        self.kparmax_surv=kparmax_surv
        self.Nkpar_surv=len(self.kpar_surv)
        self.bmin=bmin
        self.bmax=bmax
        kperp_surv=kperp(self.nu_ctr,self.bmin,self.bmax)
        kperpmin_surv=kperp_surv[0]
        kperpmax_surv=kperp_surv[-1]
        self.kperp_surv=kperp_surv
        self.kperpmin_surv=kperpmin_surv
        self.kperpmax_surv=kperpmax_surv
        self.Nkperp_surv=len(self.kperp_surv)

        self.kmin_surv=np.sqrt(kperpmin_surv**2+kparmin_surv**2)
        self.kmax_surv=np.sqrt(kperpmax_surv**2+kparmax_surv**2)

        self.synth_Nz=self.Nchan
        print("beam_effects.__init__: self.synth_Nz=",self.synth_Nz)
        print("beam_effects.__init__: self.bandwidth,self.Deltanu,self.Nchan=",self.bandwidth,self.Deltanu,self.Nchan)

        self.fgfreqs=np.asarray([self.nu_lo.value,self.nu_hi.value])*self.nu_ctr.unit

        self.N_timesteps=           N_timesteps
        print("beam_effects.__init__: CST_f_head_syst=",CST_f_head_syst)
        if CST_f_head_syst=="":
            print("N_CST_types None protection activated")
            N_CST_types=1
        else:
            N_CST_types=len(CST_f_head_syst)# safe again now that there's a placeholder element for the fidu type
        print("beam_effects.__init__: N_CST_types =",N_CST_types)

        if np.all(pointing_errors==[[0.,0.,0.]]):
            N_pointing_errors=[0]
        else:
            N_pointing_errors=np.arange(0,len(pointing_errors)) # Oct 17th: experimenting with removing the +1
        print("N_pointing_errors=",N_pointing_errors)
        # assert(1==0), "checking N pointing errors"
        N_pointing_errors_max=np.max(N_pointing_errors)

        CST_hi_safe=CST_hi.to(CST_deltanu.unit)
        CST_lo_safe=CST_lo.to(CST_deltanu.unit)

        CST_freqs, \
        _, _, _, \
        _, \
        _, CST_z_vec, \
        _, _ = discretize_LoS(CST_lo_safe, CST_hi_safe, CST_deltanu)
    
        CSTsynth_xy_ext=2*transverse_half_angle*self.comoving_mid # stricter than the horizon limit. 2x is to account for +/- approved-small-angle from boresight
        CSTsynth_xy_vec= CSTsynth_xy_ext*fftshift(fftfreq(Npix))
        np.savetxt("Lxyz.txt",[CSTsynth_xy_ext.value, self.synth_comoving_extent.value])
        self.Npix=Npix
        kperpmin_synthCST=twopi/CSTsynth_xy_ext
        kperpmax_synthCST=Npix/CSTsynth_xy_ext*pi
        kparmin_synth=twopi/self.synth_comoving_extent
        kparmax_synth=self.Nchan/self.synth_comoving_extent*pi
        print("synth k-perp extent:",kperpmin_synthCST,kperpmax_synthCST)
        print("synth k-par  extent:",kparmin_synth,kparmax_synth)

        if beam_sim_directory!="":
            middle_name=str(CST_lo.value)+"_"+str(CST_hi.value)+"_"+str(CST_deltanu.value)
            already_imported_fidu_CST=Path("fidu_CST_"+str(CST_lo.value)+"_"+str(CST_hi.value)+"_"+str(CST_deltanu.value)+"_MHz.npy").is_file()
            if heavy_beam_recalc and not already_imported_fidu_CST:
                fidu=reconfigure_CST_beam(CST_lo,CST_hi,CST_deltanu,Nxy=Npix,
                                            beam_sim_directory=beam_sim_directory,f_head=CST_f_head_fidu,
                                            transverse_half_angle=transverse_half_angle,
                                            f_mid1=f_mid1,f_mid2=f_mid2,f_tail=f_tail,box_outname="fidu_box_"+ioname)
                fidu.construct_CST_box()
                print("generated fidu beam box\n")
                fidu_box=fidu.box
                np.save("fidu_CST_"+middle_name+"_MHz.npy",fidu_box)
                if N_CST_types==1:
                    print("saving fidu box as syst box ensemble b/c there is only 1 CST type")
                    np.save("syst_CST_"+str(N_CST_types)+"_"+middle_name+"_MHz.npy",np.expand_dims(fidu_box,0)) # for compatibility with the avoid-double-imports workaround
            else:
                fidu_box=  np.load("fidu_CST_"+middle_name+"_MHz.npy")

                ioname_base_case=ioname.replace("N_CST_types_"+str(N_CST_types),"N_CST_types_1")
                ioname_base_case=ioname_base_case.replace("N_ptg_err_"+str(N_pointing_errors_max),"N_ptg_err_0")
            N_CST_z=len(CST_z_vec)

            syst_boxes=np.zeros((N_CST_types,Npix,Npix,N_CST_z)) # this needs to be 4D to be forward-compatible with the new iteration strategy in simulate_array
            syst_boxes[0,:,:,:]=fidu_box
            # philosophical pivot: temporarily deprecate pointing errors for the fidu class. I can include it in the syst list if I want to also apply pointing errors there. this will streamline resolving the issue where the 0th syst box encountered from the ensemble is actually just another copy of the syst box
            already_imported_syst_CST=False
            if N_CST_types>1:
                already_imported_syst_CST=Path("syst_CST_"+str(N_CST_types)+"_"+middle_name+"_MHz.npy").is_file()
                print("path check: N_CST_types, already_imported_syst_CST=",N_CST_types,already_imported_syst_CST)
            if CST_f_head_syst=="": # prevent redundant CST translation
                already_imported_syst_CST=True
            print("a, b, a and b: heavy_beam_recalc and not already_imported_syst_CST:",heavy_beam_recalc,already_imported_syst_CST,(heavy_beam_recalc and not already_imported_syst_CST))
            if heavy_beam_recalc and not already_imported_syst_CST:
                k=1
                for i,CST_f_head_syst_i in enumerate(CST_f_head_syst):
                    if CST_f_head_syst_i is not None:
                        print("reimporting syst ensemble")
                        syst=reconfigure_CST_beam(CST_lo,CST_hi,CST_deltanu,Nxy=Npix,
                                                    beam_sim_directory=beam_sim_directory,f_head=CST_f_head_syst_i,
                                                    transverse_half_angle=transverse_half_angle,
                                                    f_mid1=f_mid1,f_mid2=f_mid2,f_tail=f_tail,box_outname="syst_box_"+ioname)
                        syst.construct_CST_box()
                        print("generated syst beam box\n")
                        syst_boxes[k,:,:,:]=syst.box
                        k+=1
                
                np.save("syst_CST_"+str(N_CST_types)+"_"+middle_name+"_MHz.npy",syst_boxes)
            else:
                print("importing syst ensemble")
                syst_boxes=np.load("syst_CST_"+str(N_CST_types)+"_"+middle_name+"_MHz.npy")
                print("syst_boxes.shape=",syst_boxes.shape)

            CST_domain=(CSTsynth_xy_vec,CSTsynth_xy_vec,CST_z_vec)
            self.CST_z_vec=CST_z_vec
            self.CSTsynth_xy_ext=CSTsynth_xy_ext
            if N_CST_types>1:
                print("np.sum(syst_boxes[0,:,:,:]-fidu_box)=",np.sum(syst_boxes[0,:,:,:]-fidu_box))

            print("CONFIGURING SHAPE OF CST SYST ENSEMBLE: FIRST TWO DIMS ARE N_CST_types,N_pointing_errors_max+1")
            print("N_CST_types,N_pointing_errors_max+1 =",N_CST_types,N_pointing_errors_max+1)
            CST_syst_ensemble=np.zeros((N_CST_types,N_pointing_errors_max+1,Npix,Npix,N_CST_z))
            CST_syst_ensemble[:,0,:,:,:]=syst_boxes # situate the pointing error–free versions
            print("CST_syst_ensemble.shape=",CST_syst_ensemble.shape)

            q=1 # literally only remaining use is in the file name of one comprehensive slice figure
            if type(pointing_errors[0])==float:
                pointing_errors_to_loop_over=[pointing_errors]
            elif pointing_errors is not None:
                pointing_errors_to_loop_over=pointing_errors
            else:
                pointing_errors_to_loop_over=[[0.,0.,0.]]
            for i,syst_box in enumerate(syst_boxes):
                print("pointing_errors_to_loop_over=",pointing_errors_to_loop_over)
                if N_pointing_errors_max>0:
                    for j in range(1,len(pointing_errors_to_loop_over)):
                        pointing_error=pointing_errors_to_loop_over[j]
                    # for j,pointing_error in enumerate(pointing_errors_to_loop_over):
                        repointed=repoint_beam(CST_domain,syst_box,pointing_error)
                        CST_syst_ensemble[i,j,:,:,:]=repointed # Oct 17th: removed the +1 from j+1
                        q+=1
            print("finished repointing beams for this complexity case")
            
            if heavy_beam_recalc: # redo the beam synthesis
                print("about to synthesize fiducial CST beam")
                fidu_synthesis=simulate_array(array_version=array_version,N_timesteps=self.N_timesteps,N_hrs=N_hrs,
                                                    nu_ctr=nu_ctr,
                                                    distribution="random",Npix=Npix, transverse_half_angle=transverse_half_angle,
                                                    Delta_nu=delta_nu,
                                                    sub_ensemble_of_CST_beams=fidu_box,
                                                    CSTsynth_xy=CSTsynth_xy_vec,CST_freqs=CST_freqs,
                                                    supplementary_name=ioname)
                fidu_synthesis.stack_to_box()
                print("finished synthesizing fiducial CST synth beam")
                fidu_box_MM=fidu_synthesis.MM
                if N_CST_types>1 or N_pointing_errors_max>0:
                    print("fidu_box.shape, CST_syst_ensemble.shape =",fidu_box.shape, CST_syst_ensemble.shape)
                    # assert not np.all(fidu_box==CST_syst_ensemble[0,0,:,:,:]), "CST syst ensemble should not include fidu beam" # this is no longer part of my philosophy
                    print("*****beam_effects.__init__: CST_syst_ensemble.shape =",CST_syst_ensemble.shape)
                    syst_aware_ensemble=[fidu_box,CST_syst_ensemble]
                    print("beam_effects.__init__: len(syst_aware_ensemble), len(syst_aware_ensemble[1]) =",len(syst_aware_ensemble), len(syst_aware_ensemble[1]),"*****")
                    print("about to synthesize systematics-laden CST synth beam")
                    syst_synthesis=simulate_array(array_version=array_version,N_timesteps=self.N_timesteps,N_hrs=N_hrs,
                                                        nu_ctr=nu_ctr,
                                                        distribution=antenna_distribution,Npix=Npix, transverse_half_angle=transverse_half_angle,
                                                        Delta_nu=delta_nu,
                                                        sub_ensemble_of_CST_beams=syst_aware_ensemble,
                                                        CSTsynth_xy=CSTsynth_xy_vec,CST_freqs=CST_freqs,
                                                        supplementary_name=ioname)
                    syst_synthesis.stack_to_box()
                    syst_box_MM=syst_synthesis.MM
                    weights_synth=syst_synthesis.weights
                else:
                    syst_box_MM=np.copy(fidu_box_MM)
                    weights_synth=fidu_synthesis.weights

                print("finished synthesizing systematic-laden CST synth beam")

                np.save("fidu_box_MM_"+ioname+".npy",fidu_box_MM)
                # assert 1==0, "just re-synthesizing a single MM for use in the end-to-end test"
                np.save("syst_box_MM_"+ioname+".npy",syst_box_MM)
                np.save("weights_synth_"+ioname+".npy",weights_synth)
                print("saved synthesized beam")
            else: 
                fidu_box_MM=np.load("fidu_box_MM_"+ioname+".npy")
                syst_box_MM=np.load("syst_box_MM_"+ioname+".npy")
                weights_synth=np.load("weights_synth_"+ioname+".npy")
                print("loaded synthesized beam")
            print("finished importing/constructing synthesized CST beam")
            print("fidu_box_MM.shape=",fidu_box_MM.shape)

            if N_CST_types>1:
                print("np.sum(fidu_box_MM-syst_box_MM) = ", np.sum(fidu_box_MM-syst_box_MM))
                # assert np.sum(fidu_box_MM-syst_box_MM)>1e-8, "fidu and syst boxes should be meaningfully different, following from different input CST"
            comprehensive_slice_figure(fidu_box_MM-syst_box_MM, 
                                    norm="symlog",
                                    cmap="RdBu",
                                    name="MM_fidu_minus_syst")
                        
            self.fiduMM=fidu_box_MM
            self.systMM=syst_box_MM

            self.synth_Delta_z=self.synth_comoving_extent/self.synth_Nz

            comprehensive_slice_figure(fidu_box_MM, 
                                    norm="log",
                                    cmap=cmasher.horizon,
                                    name="MM_Nij_eq_{}.png".format(q-1))

        # groundwork-informed forecasting considerations
        self.P_fid_for_cont_pwr=P_fid_for_cont_pwr
        self.k_idx_for_window=k_idx_for_window

        # numerical protections for assorted k-ranges
        kmin_box_and_init=(1-init_and_box_tol)*self.kmin_surv
        kmax_box_and_init=(1+init_and_box_tol)*self.kmax_surv
        kmin_CAMB=(1-CAMB_tol)*kmin_box_and_init
        kmax_CAMB=(1+CAMB_tol)*kmax_box_and_init*np.sqrt(3) # factor of sqrt(3) from pythag theorem for box to make extrapolation less likely to be necessary
        ksph,self.Ptruesph=self.get_21cm_power_spec(self.pars_set_cosmo,0.1*kmin_CAMB,10*kmax_CAMB)
        self.ksph=ksph/u.Mpc # by construction
        self.LoS_apo=LoS_apo
        self.transverse_apo=transverse_apo

        # precision control for numerical derivatives
        self.ftol_deriv=ftol_deriv
        self.eps=eps
        self.maxiter=maxiter

        self.frac_tol_conv=frac_tol_conv
        
        # considerations for printing the calculated bias results
        self.pars_forecast_names=pars_forecast_names
        assert (len(pars_forecast)==len(pars_forecast_names))

        # placeholders for forecasting-relevant matrices
        self.del_P_del_pars=np.zeros((self.N_pars_forecast,self.Nkpar_surv,self.Nkperp_surv))
        self.F=None
        self.B=None

    def get_21cm_power_spec(self,pars_use:np.ndarray,minkh:float=1e-4/u.Mpc,maxkh:float=1./u.Mpc,
                            A_HI_sq=3.55, # we definitely don't have this many sig figs, but this is a plausible enough value to use for now, taken from the first row of Table 2 of the CHIME/cosmology 2026 interpretation paper, which has a frequency conveniently pretty close to the 600 MHz sim I've been doing a bunch of tests with.  this is also their no-disclaimers best-fit value in the middle of the right-hand column of pg. 2
                            ): # get matter power spec from CAMB
        """
        same patchwork model as in CHIME 2026 (https://arxiv.org/abs/2603.25680)
        but defer FoG to resample_P_fid_on_grid
        """
        N_zs=5
        z_ctr_idx=int(np.median(np.arange(1,N_zs+1)))
        z=[self.z_ctr+i for i in np.linspace(self.z_ctr/2,-self.z_ctr/2,N_zs,endpoint=True)] # matter power interpolator does better with more redshifts
        H0,ombh2,ommh2,As,ns,_=pars_use
        omch2=ommh2-ombh2
        h=H0/100.

        pars_use_internal=camb.set_params(H0=H0.value, ombh2=ombh2.value, omch2=omch2.value, ns=ns, mnu=0.06, omk=Omegak)
        pars_use_internal.Transfer.transfer_type = camb.model.Transfer_b
        pars_use_internal.InitPower.set_params(As=As,ns=ns,r=0)
        maxkh=maxkh.to(1/u.Mpc)
        minkh=minkh.to(1/u.Mpc)
        pars_use_internal.set_matter_power(redshifts=z, kmax=maxkh.value*h.value)
        results = camb.get_results(pars_use_internal)
        hub_un=False
        matter_power_interpolator=results.get_matter_power_interpolator(nonlinear=True, hubble_units=hub_un, k_hunit=False)

        if hub_un:
            lengco_units=u.Mpc/littleh
        else:
            lengco_units=u.Mpc

        k_CAMB=np.linspace(minkh.value,maxkh.value,self.N_theory_k)/lengco_units
        P_m=matter_power_interpolator.P(self.z_ctr,k_CAMB.value)*lengco_units**3

        Hz= results.hubble_parameter(z[z_ctr_idx])*u.km/u.s/u.Mpc
        Hz=Hz.to(H0.unit)
        h=h.to(u.km/u.s/u.Mpc)
        self.h=h
        Omega_HI=4e-4*(1+self.z_ctr)**0.6 # Crichton et al. 2015 fitting function; cf. eq. 5 of the CHIME/cosmology 2026 interpretation paper
        T_b_bar=191.06*(h.value*H0/Hz*Omega_HI*(1+self.z_ctr)**2) *u.mK # cf. eq. 3 of the CHIME/cosmology 2026 interpretation paper
        bias_term_sq= A_HI_sq/(1e6*Omega_HI**2) # cf. eq. 24 of the CHIME/cosmology 2026 interpretation paper
        P_21=T_b_bar**2 *bias_term_sq *P_m # * D_FoG_HI**2

        return k_CAMB,P_21
    
    def unbin_to_Pcyl(self,pars_to_use:np.ndarray,kperp_to_use:np.ndarray=None,kpar_to_use:np.ndarray=None): # interpolate a spherically binned CAMB MPS to provide MPS values for a cylindrically binned k-grid of interest (nkpar x nkperp)
        if kperp_to_use is None:
            kperp_to_use=self.kperp_surv
        if kpar_to_use is None:
            kpar_to_use=self.kpar_surv
        k,Psph_use=self.get_21cm_power_spec(pars_to_use,minkh=0.1*self.kmin_surv,maxkh=10*self.kmax_surv)
        CAMBlength=len(Psph_use)
        k=k.reshape((CAMBlength,))
        Psph_use=Psph_use.reshape((CAMBlength,))
        k_unique, unique_idx = np.unique(k, return_index=True)
        Psph_use = Psph_use[unique_idx]
        k = k_unique

        self.Psph=Psph_use
        kperp_grid,kpar_grid=np.meshgrid(kperp_to_use,kpar_to_use, indexing="ij")
        kmag_grid=np.sqrt(kpar_grid**2+kperp_grid**2)
        Nkperp_use=len(kperp_to_use)
        Nkpar_use=len(kpar_to_use)
        Nk=Nkperp_use*Nkpar_use
        kmag_grid_flat=np.reshape(kmag_grid,(Nk,),order="C")
        sort_array=np.argsort(kmag_grid_flat)
        kmag_grid_flat_sorted=kmag_grid_flat[sort_array]

        Pcyl=np.zeros(Nk)
        interpolator=RGI((k.value,),Psph_use,
                         bounds_error=False,fill_value=None)
        Pcyl[sort_array]=interpolator(kmag_grid_flat_sorted[:, None])
        Pcyl=np.reshape(Pcyl,(Nkperp_use,Nkpar_use),order="C")*Psph_use.unit

        return kpar_grid,kperp_grid,Pcyl
    
    def get_pwr_law_FG_ingredient(self,              # synchrotron and free-free FG emission are both well described by power laws. cf. Liu & Tegmark 2011 (https://arxiv.org/abs/1106.0007)
                                  Tref,nuref,        # temp and freq to which this kind of power law FG are referenced
                                  alpha,sigma_alpha, # spectral index and its spread for this kind of power law FG (cf. Liu 2011)
                                  rngseed=438): 
        
        # generate a slice of white noise
        fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_Delta_z,
                       P_fid=self.P_flat,k_fid=self.k_for_flat,
                       Nxy=self.Npix,Nz=1,
                       seed=rngseed,nu_ctr=self.nu_ctr) 
        fg.generate_GRF()
        white_noise_slice=fg.T_pristine.to(Tref.unit).value

        # bookkeeping to prep for power law
        freqs_in_ref_unit=self.freqs_for_fg.to(nuref.unit) 
        fg_box_this_ingredient=np.zeros((self.Npix,self.Npix,self.Nchan))
        rng=np.random.default_rng(rngseed+1)
        freq_ratios=freqs_in_ref_unit/nuref
        slice_of_alphas=rng.normal(loc=alpha, scale=sigma_alpha, size=(self.Npix,self.Npix))

        # apply LoS power law renormalization to each slice  
        for i,freq_ratio_i in enumerate(freq_ratios):
            fg_slice = Tref.value*freq_ratio_i**slice_of_alphas *white_noise_slice
            fg_box_this_ingredient[:,:,i]=fg_slice

        fg_box_this_ingredient*=Tref.unit
        fg_box_this_ingredient=fg_box_this_ingredient.to(u.mK)
        return fg_box_this_ingredient # centre-origin (fftshifted)

    def calc_power_contamination(self, isolated:bool=False): # Monte Carlo numerical windowing of beam-aware brightness temp boxes to yield several cylindrically power spectra of interest for forecasting and diagnostics. various states of beam knowledge and fiducial spectrum as appropriate (see Memos I-II)
        if self.P_fid_for_cont_pwr is None:
            P_cosmo=np.reshape(self.Ptruesph,(self.N_theory_k),order="C")
        elif self.P_fid_for_cont_pwr=="window": # make the fiducial power spectrum a numerical top hat
            P_cosmo=np.zeros(self.N_theory_k)
            P_cosmo[self.k_idx_for_window]=1.
            P_cosmo*=u.mK**2*u.Mpc**3 # by design, not brittle
        else:
            raise ValueError("unknown P_fid_for_cont_pwr")

        foreground_temp_unit=u.K
        N_flat=10*self.Nkpar_surv
        P_flat=np.ones(N_flat) *foreground_temp_unit**2 *self.comoving_mid.unit**3
        self.P_flat=P_flat
        self.k_for_flat=np.linspace(self.kparmin_surv,self.kparmax_surv,10*self.Nkpar_surv)
        if self.layer_foregrounds:
            self.freqs_for_fg=np.linspace(self.nu_hi.value,self.nu_lo.value, # descending in frequency to match the iteration over increasing redshift
                                           self.Nchan,endpoint=True)*self.Deltanu.unit
            fg_box=np.zeros((self.Npix,self.Npix,self.Nchan))*u.mK
            fg_info_cases=[ [335.4*foreground_temp_unit, 150*u.MHz, -2.8,  0.1],   # synchrotron
                            [33.5 *foreground_temp_unit, 150*u.MHz, -2.15, 0.01] ] # free-free
            for fg_info in tqdm(fg_info_cases):
                Tref,nuref,alpha,sigma_alpha=fg_info
                fg_box_ingredient=self.get_pwr_law_FG_ingredient(Tref,nuref,alpha,sigma_alpha)
                fg_box+=fg_box_ingredient
            self.fg_box=fg_box # centre-origin

            fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                           LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                           T_pristine=fg_box)
            fg.generate_P()
            print("fg.P_unbinned.shape=",fg.P_unbinned.shape)
            fg.bin_power()
            self.P_xx_xx_xx_fg=fg.P_binned *fg_box.unit**2 *self.comoving_mid.unit**3
            print("                           fg power calc complete")

        print("Lz that will be used to initialize cosmo_stats: ",self.synth_comoving_extent)
        co_fi_xx_fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                P_fid=P_cosmo,k_fid=self.ksph, 
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                MM=self.fiduMM,
                                frac_tol=self.frac_tol_conv,seed=self.seed,    
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr,fg_box=fg_box) 
        self.kperpbins_internal=co_fi_xx_fg.kperpbins
        self.kparbins_internal=co_fi_xx_fg.kparbins
        co_fi_sy_fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                P_fid=P_cosmo,k_fid=self.ksph,
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                MM=self.systMM, MM2=self.fiduMM,
                                frac_tol=self.frac_tol_conv,seed=self.seed,
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr,fg_box=fg_box)
        xx_fi_sy_fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                T_pristine=fg_box,
                                MM=self.systMM, MM2=self.fiduMM,
                                frac_tol=self.frac_tol_conv,seed=self.seed,
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr)
        xx_fi_xx_fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                T_pristine=fg_box,
                                MM=self.fiduMM,
                                frac_tol=self.frac_tol_conv,seed=self.seed,
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr)
        co_fi_xx_xx=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                P_fid=P_cosmo,k_fid=self.ksph, 
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                MM=self.fiduMM,
                                frac_tol=self.frac_tol_conv,seed=self.seed,    
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr)
        co_fi_sy_xx=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                P_fid=P_cosmo,k_fid=self.ksph, 
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                MM=self.systMM, MM2=self.fiduMM,
                                frac_tol=self.frac_tol_conv,seed=self.seed,    
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr)
        co_xx_xx_fg=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                                P_fid=P_cosmo,k_fid=self.ksph, 
                                Nxy=self.Npix,Nz=self.synth_Nz,
                                frac_tol=self.frac_tol_conv,seed=self.seed,    
                                LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                                wedge_cut=self.wedge_cut,nu_ctr=self.nu_ctr,fg_box=fg_box)

        recalc_co_fi_xx_fg=False
        recalc_co_fi_sy_fg=False
        recalc_xx_fi_sy_fg=False
        recalc_xx_fi_xx_fg=False
        recalc_co_fi_xx_xx=False
        recalc_co_fi_sy_xx=False
        recalc_co_xx_xx_fg=False
        if isolated==False:
            recalc_co_fi_xx_fg=True
            recalc_co_fi_sy_fg=True
            recalc_xx_fi_sy_fg=True
            recalc_xx_fi_xx_fg=True
            recalc_co_fi_xx_xx=True
            recalc_co_fi_sy_xx=True
            recalc_co_xx_xx_fg=True
        
        elif isolated=="co_fi_xx_fg":
            recalc_co_fi_xx_fg=True
        elif isolated=="co_fi_sy_fg":
            recalc_co_fi_sy_fg=True
        elif isolated=="xx_fi_sy_fg":
            recalc_xx_fi_sy_fg=True
        elif isolated=="xx_fi_xx_fg":
            recalc_xx_fi_xx_fg=True
        elif isolated=="co_fi_xx_xx":
            recalc_co_fi_xx_xx=True
        elif isolated=="co_fi_sy_xx":
            recalc_co_fi_sy_xx=True
        elif isolated=="co_xx_xx_fg":
            recalc_co_xx_xx_fg=True

        if recalc_co_fi_xx_fg:
            co_fi_xx_fg.power_Monte_Carlo(interfix="co_fi_xx_fg")
            self.N_per_realization= co_fi_xx_fg.N_per_realization
            self.P_co_fi_xx_fg=     co_fi_xx_fg.P_binned_MC_complete
            self.kperp_for_cosmo=  co_fi_xx_fg.kperpbins
            self.kpar_for_cosmo=   co_fi_xx_fg.kparbins
            print("cosmo + fidu beam +        fg MC         complete")
        if recalc_co_fi_sy_fg:
            co_fi_sy_fg.power_Monte_Carlo(interfix="co_fi_sy_fg")
            if not recalc_co_fi_xx_fg:
                self.N_per_realization= co_fi_sy_fg.N_per_realization
                self.kperp_for_cosmo=  co_fi_sy_fg.kperpbins
                self.kpar_for_cosmo=   co_fi_sy_fg.kparbins
            self.P_co_fi_sy_fg=         co_fi_sy_fg.P_binned_MC_complete
            print("cosmo + fidu beam + syst + fg MC         complete")
        if recalc_xx_fi_sy_fg:
            xx_fi_sy_fg.generate_P() # lack of interfix is not a problem because this is a quick calculation so there was never a need for hourly saves
            xx_fi_sy_fg.bin_power()
            if not recalc_co_fi_xx_fg:
                self.N_per_realization= xx_fi_sy_fg.N_per_realization
                self.kperp_for_cosmo=  xx_fi_sy_fg.kperpbins
                self.kpar_for_cosmo=   xx_fi_sy_fg.kparbins
            self.P_xx_fi_sy_fg=         xx_fi_sy_fg.P_binned *xx_fi_sy_fg.power_unit
            print("        fidu beam + syst + fg power calc complete")
        if recalc_xx_fi_xx_fg:
            xx_fi_xx_fg.generate_P()
            xx_fi_xx_fg.bin_power()
            if not recalc_co_fi_xx_fg:
                self.N_per_realization= xx_fi_xx_fg.N_per_realization
                self.kperp_for_cosmo=  xx_fi_xx_fg.kperpbins
                self.kpar_for_cosmo=   xx_fi_xx_fg.kparbins
            self.P_xx_fi_xx_fg=         xx_fi_xx_fg.P_binned *xx_fi_xx_fg.power_unit
            print("        fidu beam +      + fg power calc complete")
        if recalc_co_fi_xx_xx:
            co_fi_xx_xx.power_Monte_Carlo(interfix="co_fi_xx_xx")
            if not recalc_co_fi_xx_fg:
                self.N_per_realization= co_fi_xx_xx.N_per_realization
                self.kperp_for_cosmo=  co_fi_xx_xx.kperpbins
                self.kpar_for_cosmo=   co_fi_xx_xx.kparbins
            self.P_co_fi_xx_xx=         co_fi_xx_xx.P_binned_MC_complete
            print("cosmo + fidu beam             MC         complete")
        if recalc_co_fi_sy_xx:
            co_fi_sy_xx.power_Monte_Carlo(interfix="co_fi_sy_xx")
            if not recalc_co_fi_xx_fg:
                self.N_per_realization= co_fi_sy_xx.N_per_realization
                self.kperp_for_cosmo=  co_fi_sy_xx.kperpbins
                self.kpar_for_cosmo=   co_fi_sy_xx.kparbins
            self.P_co_fi_sy_xx=         co_fi_sy_xx.P_binned_MC_complete
            print("cosmo + fidu beam + syst      MC         complete")
        if recalc_co_xx_xx_fg:
            co_xx_xx_fg.power_Monte_Carlo(interfix="co_xx_xx_fg")
            if not recalc_co_fi_xx_fg:
                self.N_per_realization= co_xx_xx_fg.N_per_realization
                self.kperp_for_cosmo=  co_xx_xx_fg.kperpbins
                self.kpar_for_cosmo=   co_xx_xx_fg.kparbins
            self.P_co_xx_xx_fg= co_xx_xx_fg.P_binned_MC_complete
            print("cosmo +                    fg MC         complete")
        COSMOTEST=cosmo_stats(self.CSTsynth_xy_ext,Lz=self.synth_comoving_extent,
                              P_fid=P_cosmo,k_fid=self.ksph, 
                              Nxy=self.Npix,Nz=self.synth_Nz,
                              LoS_apo=self.LoS_apo,transverse_apo=self.transverse_apo,
                              frac_tol=self.frac_tol_conv,seed=self.seed,nu_ctr=self.nu_ctr)
        COSMOTEST.power_Monte_Carlo(interfix="CO_XX_XX_XX_") # extra underscore is because numpy is fine with case-sensitive file names but MacOS is not :(
        self.P_CO_XX_XX_XX=COSMOTEST.P_binned_MC_complete
        print("COSMO                         MC         COMPLETE")

        _,_,P_co_xx_xx_xx=self.unbin_to_Pcyl(self.pars_set_cosmo, 
                                             kperp_to_use=self.kperp_for_cosmo[:-1]+0.5*(self.kperp_for_cosmo[1]-self.kperp_for_cosmo[0]), 
                                             kpar_to_use=self.kpar_for_cosmo[:-1]+0.5*(self.kpar_for_cosmo[1]-self.kpar_for_cosmo[0]))
        self.P_co_xx_xx_xx=P_co_xx_xx_xx

        if isolated==False:
            self.Pcont_cyl=self.P_co_fi_sy_fg-self.P_co_fi_xx_fg

    def cyl_partial(self,n:int): # cylindrically binned matter power spectrum partial WRT one cosmo parameter
        dparn=self.dpar[n]
        pcopy=self.pars_set_cosmo.copy()
        pndispersed=pcopy[n]+np.linspace(-2,2,5)*dparn

        _,_,Pcyl=self.unbin_to_Pcyl(pcopy)
        P0=np.mean(np.abs(Pcyl))+self.eps
        tol=self.ftol_deriv*P0 # generalizes tol=ftol*f0 from PHYS512

        pcopy[n]=pcopy[n]+2*dparn 
        _,_,Pcyl_2plus=self.unbin_to_Pcyl(pcopy)
        pcopy=self.pars_set_cosmo.copy()
        pcopy[n]=pcopy[n]-2*dparn
        _,_,Pcyl_2minu=self.unbin_to_Pcyl(pcopy)
        deriv1=(Pcyl_2plus-Pcyl_2minu)/(4*self.dpar[n])

        pcopy=self.pars_set_cosmo.copy()
        pcopy[n]=pcopy[n]+dparn
        _,_,Pcyl_plus=self.unbin_to_Pcyl(pcopy)
        pcopy=self.pars_set_cosmo.copy()
        pcopy[n]=pcopy[n]-dparn
        _,_,Pcyl_minu=self.unbin_to_Pcyl(pcopy)
        deriv2=(Pcyl_plus-Pcyl_minu)/(2*self.dpar[n])

        Pcyl_dif=Pcyl_plus-Pcyl_minu
        if (np.mean(Pcyl_dif)<tol): # might be too strict or loose a condition
            estimate=(4*deriv2-deriv1)/3
            self.iter=0 # reset for next time
            self.del_P_del_pars[n,:,:]=estimate
        else:
            pnmean=np.mean(np.abs(pndispersed)) # the np.abs part should be redundant because, by this point, all the k-mode values and their corresponding dpns and Ps should be nonnegative, but anyway... numerical stability or something idk
            Psecond=np.abs(np.mean(2*self.Pcyl-Pcyl_minu-Pcyl_plus))/self.dpar[n]**2 # an estimate!! break out of the vicious cycle of not having enough info
            dparn=np.sqrt(self.eps*pnmean*P0/Psecond)
            self.dpar[n]=dparn # send along knowledge of the updated step size
            self.iter+=1
            self.cyl_partial(n) # recurse
            if self.iter==self.maxiter:
                print("failed to converge in {:d} iterations".format(self.maxiter))
                fallback=(4*deriv2-deriv1)/3
                print("RETURNING fallback")
                self.iter=0 # still need to reset for next time
                self.del_P_del_pars[n,:,:]=fallback

    def compute_del_P_del_pars(self): # builds a (N_pars_forecast,Nkperp,Nkpar) array of the partials of the cylindrically binned MPS WRT each cosmo param in the forecast
        for n in range(self.N_pars_set_cosmo):
            self.iter=0 # b/c starting a new partial deriv calc.
            self.cyl_partial(n)

    def compute_noise(self):
        assert self.N_per_realization is not None, "try calling the compute_noise() method again after running calc_power_contamination()"
        self.sample_variance=np.sqrt(2/self.N_per_realization)*self.P_co_fi_sy_fg # rescale according to the number of realizations 

        sen=CHORD_sense(spacing=[self.b_EW,self.b_NS], n_side=[self.N_EW,self.N_NS], orientation=def_offset, center=None, dish_diameter=D, # array layout
                        freq_cen=self.nu_ctr, integration_time=integration_s*u.s, time_per_day=hrs_per_night, n_days=100, bandwidth=self.bandwidth, # obs config
                        Trcv=35*u.K, latitude=DRAO_lat, tsky_ref_freq=400.*u.MHz, tsky_amplitude=25*u.K, # what's going on with the sky?
                        coherent=False, horizon_buffer=0.1*littleh/u.Mpc, foreground_model="optimistic") # processing details
        sen.sense2d()
        kperp_from_21cmSense=sen.sense2d_kperp
        kpar_from_21cmSense=sen.sense2d_kpar
        thnoise_21cmSense=sen.sense2d_P
        kperp_surv_grid,kpar_surv_grid=np.meshgrid(self.kperp_surv,self.kpar_surv, indexing="ij")
        thnoise_surv=RGI((kperp_from_21cmSense.value,kpar_from_21cmSense.value),thnoise_21cmSense,
                          bounds_error=False,fill_value=None)(np.array([kperp_surv_grid.value,kpar_surv_grid.value]).T).T
        self.thermal_noise=thnoise_surv
        self.all_sigmasuncs=self.thermal_noise+self.sample_variance # ensemble stats + 21cmSense

    def compute_F(self):
        if np.all(self.del_P_del_pars==0):
            self.compute_del_P_del_pars()
        if self.uncs is None:
            self.compute_noise()

        V=0.*self.del_P_del_pars
        for i in range(self.N_pars_forecast):
            V[i,:,:]=self.del_P_del_pars[i,:,:]/self.uncs # elementwise division for an nkpar x nkperp slice
        self.V=V
        V_completely_transposed=np.transpose(V,axes=(2,1,0))
        self.V_completely_transposed=V_completely_transposed
        self.F=np.einsum("ijk,kjl->il",V,V_completely_transposed)
        print("computed F")

    def compute_B(self):
        if self.del_P_del_pars is None:
            self.compute_del_P_del_pars()
        if self.uncs is None:
            self.compute_noise()
        
        self.Pcont_div_sigma=self.Pcont_cyl/self.uncs
        self.B=np.einsum("jk,ijk->i",self.Pcont_div_sigma,self.V)
        print("computed B")  
        
    def bias(self): # collect the ingredients of the parameter bias calculation
        self.compute_del_P_del_pars()
        print("built partials")
        self.calc_power_contamination()
        print("computed Pcont")

        self.compute_noise()
        print("computed uncertainties at each k-mode")

        if self.F is None:
            self.compute_F()
        if self.B is None:
            self.compute_B()
        self.biases=(np.linalg.inv(self.F)@self.B).reshape((self.N_pars_forecast,))
        print("computed b")

    def forecast_corner_plot(self,N_Fisher_samples:int=10000):
        if self.F is None:
            self.compute_F()

        C=np.linalg.inv(self.F)
        if np.any(C==np.nan):
            C=np.linalg.pinv(self.F)
        rng=np.random.default_rng()
        samples=rng.multivariate_normal(np.zeros(self.N_pars_forecast),C,size=N_Fisher_samples)
        pygtc.plotGTC(chains=samples, 
                      paramNames=self.pars_forecast_names,
                      truths=self.pars_forecast,
                      plot_name="forecast_corner_plot.png")

    def print_results(self):
        print("\n\nbias calculation results for the survey described above.................................")
        print("........................................................................................")
        for p,par in enumerate(self.pars_forecast):
            print('{:12} = {:-10.3e} with bias {:-12.5e} (fraction = {:-10.3e})'.format(self.pars_forecast_names[p], par, self.biases[p], self.biases[p]/par))
        return None
####################################################################################################################################################################################################################################

def repoint_beam(domain,beam,rot_angles=[0.,0.,0.,]):
    rot_x,rot_y,rot_z=np.asarray(rot_angles)*np.pi/180.*u.rad
    RX=np.asarray([[np.cos(rot_x),-np.sin(rot_x), 0.],
                   [np.sin(rot_x), np.cos(rot_x), 0.],
                   [0.,            0.,            1.]])
    RY=np.asarray([[ np.cos(rot_y),  0., np.sin(rot_y)],
                   [ 0.,             1., 0.],
                   [-np.sin(rot_y),  0., np.cos(rot_y)]])
    RZ=np.asarray([[1., 0.,             0.,],
                   [0., np.cos(rot_z), -np.sin(rot_z)],
                   [0., np.sin(rot_z),  np.cos(rot_z)]])
    R=RX@RY@RZ
    xvec,yvec,zvec=domain
    nx=len(xvec)
    ny=len(yvec)
    nz=len(zvec)
    N=nx*ny*nz
    x_grid,y_grid,z_grid=np.meshgrid(xvec,yvec,zvec, indexing="ij")
    x_flat=np.reshape(x_grid,(N,),order="C")
    y_flat=np.reshape(y_grid,(N,),order="C")
    z_flat=np.reshape(z_grid,(N,),order="C")
    xyz_flat=np.asarray([x_flat,y_flat,z_flat]).T # 3xN

    # philosophy here: need 3xN for R@ compatibility, but can't just use R@xyz_flat because RGI needs something with shape ((nx,),(ny,),(nz,)), not (3,N)
    x_prime_vec,_,_=R@[x_grid[:,0,0],y_grid[:,0,0],z_grid[:,0,0]] # this is probably going to take some reslicing, re-transposing, and reassembling
    _,y_prime_vec,_=R@[x_grid[0,:,0],y_grid[0,:,0],z_grid[0,:,0]]
    _,_,z_prime_vec=R@[x_grid[0,0,:],y_grid[0,0,:],z_grid[0,0,:]]

    interpolator=RGI((x_prime_vec,y_prime_vec,z_prime_vec),beam,
                     bounds_error=False,fill_value=None)
    rotated_beam_sampled_at_original_domain=interpolator(xyz_flat)
    unflattened_output=np.reshape(rotated_beam_sampled_at_original_domain,beam.shape,order="C")
    renormalized_rotated=unflattened_output/np.max(unflattened_output)
    renormalized_rotated[unflattened_output<0.]=0. # too hacky for real science

    return renormalized_rotated

"""
this class helps connect ensemble-averaged power spectrum estimates and 
cosmological brighness temperature boxes for assorted interconnected use cases:
1. generate a power spectrum that describes the statistics of a cosmo box (temp field)
2. generate GRF realizations of a cosmo box consistent with a chosen power spectrum
3. Monte Carlo effective windowing of a power spectrum by a beam
4. interpolate a power spectrum (sph, cyl, or sph->grid)
"""

class cosmo_stats(object):
    def __init__(self,
                 Lxy:float=600.*u.Mpc,Lz:float=None,                                    # physical box length (Mpc). one scaling is nonnegotiable for box->spec and spec->box calcs; the other would be useful for rectangular prism box considerations (sky plane slice is square, but LoS extent can differ)
                 T_pristine:np.ndarray=None,T_with_beam:np.ndarray=None,                # brightness temperature box realizations without ("_pristine") or with ("_beam") the beam applied (primary would be multiplied, but now the vanguard PA-CST approach uses convolution)
                 P_fid:np.ndarray=None, k_fid:np.ndarray=None,                          # power spectrum you want to window. probably comes from cosmo (like CAMB) or is flat (for a reference calculation) & Fourier space points where the fiducial power spectrum is sampled
                 Nxy:int=None,Nz:int=None,                                              # number of voxels in the x/y or z directions
                 MM:np.ndarray=None, MM2=None,                             # synth beam (box of values evaluated in config space); and white noise map for normalization
                 LoS_apo=False,transverse_apo=False,                                    # apodize along the sky plane or line-of-sight directions to suppress ringing originating from features that cut off sharply?
                 fg_box:np.ndarray=None,                                                # foregrounds to add to the signal-of-interest map (T)
                 frac_tol:float=0.1,                                                    # fractional tolerance in cosmic variance of the Monte Carlo ensemble -> used to calculate the number of realizations

                 Nkperp:int=0,Nkpar:int=0,                                              # number of k-bins in the sky plane and line of sight directions
                 kperpbins_interp:np.ndarray=None,kparbins_interp:np.ndarray=None,      # bins where you want to know about the power spectrum (if you're interested in interpolating to some binning scheme other than what you get from chopping up the box)
                 avoid_extrapolation:bool=False,                                        # whether or not to avoid extrapolation
                 seed=None,                                                             # Monte Carlo realization logistics: whether or not to subtract the monopole moment when you generate boxes (the option is mostly there if you're interested in off-label uses of this code to compute power spectra from fields that are not cosmological overdensity fields); RNG seed for predictable ensemble behaviour
                 wedge_cut:bool=False,nu_ctr=None,                                      # throw away info from k-modes inside the foreground wedge?; when using synchrotron foregrounds AND performing a wedge cut, the calling routine should specify the central frequency of the survey in question to have a physical anchor for the foregrounds. also need central freq for FoG
                 FoG=False):

        # spectrum and box
        if (Lz is None): # cubic box
            self.Lz=Lxy
            self.Lxy=Lxy
        else:            # rectangular prism box
            self.Lz=Lz
            self.Lxy=Lxy
        physical_volume=self.Lxy**2*self.Lz
        self.physical_volume=physical_volume
        self.fg_box=fg_box
        self.P_fid=P_fid
        self.FoG=FoG
        if self.FoG:
            assert nu_ctr is not None, "centre freq is required to compute FoG"
            z_ctr=nu_HI_z0/nu_ctr-1
            self.z_ctr=z_ctr
            redshift_factor=np.sqrt( Omegar/(1+z_ctr)**4 
                                    +Omegam/(1+z_ctr)**3
                                    +Omegak/(1+z_ctr)**2
                                    +OmegaLambda)
            self.h=h*redshift_factor
        self.P_fid_box=None
        self.T_with_beam=T_with_beam
        self.T_pristine=T_pristine
        if ((T_with_beam is None) and (T_pristine is None) and (P_fid is None) and (MM is None)): # require either a box or a fiducial power spec (il faut some way of determining #voxels/side; passing just Nxy is not good enough)
            raise ValueError("not enough info")
        else:                                                                  # there is possibly enough info to proceed, but still need to check for conflicts and gaps
            if ((T_pristine is not None) and (T_with_beam is not None)):
                print("WARNING: T_pristine and T_with_beam both passed; T_with_beam will be temporarily ignored and then internally overwritten to ensure consistency with beam")
                if (T_pristine.shape!=T_with_beam.shape):
                    raise ValueError("conflicting info")
                else:                                                          # use box shape to set cubic/ rectangular prism box attributes
                    Nxy, _, Nz=T_with_beam.shape
            if ((Nxy is not None) and (T_pristine is not None)):              # possible conflict: if both Nxy and a box are passed, 
                T_pristine_shape0,_,T_pristine_shape2=T_pristine.shape
                if (Nxy!=T_pristine.shape[0]):                                # but Nxy and the box shape disagree,
                    raise ValueError("conflicting info")                       # estamos en problemas
                else:
                    Nxy= T_pristine_shape0                               # otherwise, initialize the Nxy attributes
                    Nz=T_pristine_shape2
            elif (Nxy is not None and Nz is None):                                           # if Nxy was passed but T was not, use Nxy to initialize the Nxy attributes
                Nz=np.copy(Nxy)
            elif T_pristine is not None:                                                              # remaining case: T was passed but Nxy was not, so use the shape of T to initialize the Nxy attributes
                Nxy, _, Nz = T_pristine.shape
            self.Nxy=Nxy
            self.Nz=Nz

            if (P_fid is not None): # no hi fa res si the fiducial power spectrum has a different dimensionality or bin width than the realizations you plan to generate (boxes will be generated from a grid-interpolated P_fid, anyway)
                Pfidshape=P_fid.shape
                Pfiddims=len(Pfidshape)
                if (Pfiddims==2):
                    if MM is None: # trying to do a minimalistic instantiation where I merely provide a fiducial power spectrum and interpolate it
                        self.fid_Nkperp,self.fid_Nkpar=Pfidshape                   
                    else:
                        try: # see if the power spec is a CAMB-esque (1,npts) array
                            self.P_fid=np.reshape(P_fid,(Pfidshape[-1],),order="C") # make the CAMB MPS shape amenable to the calcs internal to this class
                        except: # barring that...
                            pass # treat the power spectrum as being truly cylindrically binned
                elif (Pfiddims==1):
                    self.fid_Nkperp=Pfidshape[0] # already checked that P_fid is 1d, so no info is lost by extracting the int in this one-element tuple, and fid_Nkperp being an integer makes things work the way they should down the line
                    self.fid_Nkpar=0
                elif Pfiddims==3:
                        self.P_unbinned=P_fid # this gets overwritten (intentionally so) in all but trivial binning-only cases 
                        Nxy,_,Nz=P_fid.shape
                        self.Nxy=Nxy # to replicate the flow of eval for other cases
                        self.Nz=Nz
                else:
                    raise ValueError("unsupported binning mode")
                
        # units
        self.length_unit=  Lxy.unit
        if T_pristine is not None:
            self.temp_unit=T_pristine.unit
        else:
            self.temp_unit=(self.P_fid.unit/self.length_unit**3)**0.5
        self.power_unit= self.temp_unit**2 *self.length_unit**3
        
        # config space
        if self.Nz>1 and self.Nxy>1:
            self.box_shape=(self.Nxy,self.Nxy,self.Nz)
        elif self.Nz==1:
            self.box_shape=(self.Nxy,self.Nxy)
        else:
            self.box_shape=(self.Nz,)
        self.Deltaxy=self.Lxy/self.Nxy                           # sky plane: voxel side length
        self.xy_vec_for_box=self.Lxy*fftshift(fftfreq(self.Nxy)) # sky plane Cartesian config space coordinate axis
        self.Deltaz= self.Lz/self.Nz                             # line of sight voxel side length
        self.z_vec_for_box= self.Lz*fftshift(fftfreq(self.Nz))   # line of sight Cartesian config space coordinate axis
        self.d3r=self.Deltaz*self.Deltaxy**2                     # volume element = voxel volume

        # Fourier space
        self.Deltakxy=twopi/self.Lxy                                        # voxel side length
        self.Deltakz= twopi/self.Lz
        d3k=self.Deltakxy**2*self.Deltakz                              # volume element / voxel volume
        self.kxy_vec_for_box_corner=twopi*fftfreq(self.Nxy,d=self.Deltaxy) # one Cartesian coordinate axis - non-fftshifted/ corner origin
        self.kz_vec_for_box_corner= twopi*fftfreq(self.Nz,d=self.Deltaz)
        kx_grid_corner,ky_grid_corner,kz_grid_corner=np.meshgrid(self.kxy_vec_for_box_corner,
                                                                 self.kxy_vec_for_box_corner,
                                                                 self.kz_vec_for_box_corner, indexing="ij")               # box-shaped Cartesian coords
        self.kmag_grid_corner= np.sqrt(kx_grid_corner**2+ky_grid_corner**2+kz_grid_corner**2) # k magnitudes for each voxel (need for the box generation direction)
        kmag_grid_centre=fftshift(self.kmag_grid_corner)
        self.kmag_grid_centre_flat=np.reshape(kmag_grid_centre,(self.Nxy**2*self.Nz),order="C")
        self.kmag_grid_corner_flat=np.reshape(self.kmag_grid_corner,(self.Nxy**2*self.Nz,),order="C")
        if self.Nz>1 and self.Nxy>1:
            self.kmag_grid_for_comparison=self.kmag_grid_corner
        elif self.Nz==1:
            self.kmag_grid_for_comparison=self.kmag_grid_corner[:,:,0]
        elif self.Nxy==1:
            self.kmag_grid_for_comparison=self.kmag_grid_corner[0,0,:]
              
        self.kpar_column_centre= np.abs(fftshift(self.kz_vec_for_box_corner))                                      # magnitudes of kpar for a representative column along the line of sight (z-like)
        self.kperp_slice_centre= np.sqrt(fftshift(kx_grid_corner)**2+fftshift(ky_grid_corner)**2)[:,:,0] # magnitudes of kperp for a representative slice transverse to the line of sight (x- and y-like)
        kperpgrid3,kpargrid3=np.meshgrid(self.kperp_slice_centre,self.kpar_column_centre, indexing="ij")
        kperpgrid3_flat=np.reshape(kperpgrid3,(self.Nxy**2*self.Nz,),order="C")
        kpargrid3_flat= np.reshape(kpargrid3, (self.Nxy**2*self.Nz,),order="C")

        if FoG:
            kmag_safe=np.copy(self.kmag_grid_corner)
            kmag_safe[kmag_safe==0]=1./u.Mpc # try inf (bad), 1., 0...
            kmu=np.abs(kz_grid_corner)*kz_grid_corner/kmag_safe # k-par/k
            if isinstance(kmu, Quantity):
                kmu=kmu.value
            self.kmu=kmu

        if self.Nz>1 and self.Nxy>1:
            self.transform_axes=(0,1,2)
            self.d3k=d3k
            self.iftnorm=twopi**3
        elif self.Nxy==1:
            self.transform_axes=(0) # it would've been 2 in a 3D box but this is technically a 1D box
            self.d3k=d3k
            self.iftnorm=np.copy(twopi)
        elif self.Nz==1:
            self.transform_axes=(0,1)
            self.d3k=self.Deltakxy**2
            self.iftnorm=twopi**2
        else:
            raise ValueError("Why assess a 1x1x1 box? Double-check your usage")
        
        # foreground groundwork
        self.wedge_cut=wedge_cut
        if wedge_cut:
            assert(nu_ctr is not None), "an arbitrary box <-> power spectrum translation doesn't require frequency\n"+\
                                        "info. But, when you opt into the wedge cut, you must override the None\n"+\
                                        "default in the nu_ctr keyword."
            self.kperp_corner=np.sqrt(kx_grid_corner**2+ky_grid_corner**2)
            wedge_kpar_threshold_corner=wedge_kpar(nu_ctr,self.kperp_corner)
            self.voxels_in_wedge_corner=kz_grid_corner<=wedge_kpar_threshold_corner
        
        # rng management
        self.rng=np.random.default_rng(seed)

        # if P_fid was passed, establish its values on the k grid (helpful when generating a box)
        self.k_fid=k_fid
        self.avoid_extrapolation=avoid_extrapolation
        if (self.P_fid is not None and self.k_fid is not None):
            if (len(self.P_fid.shape)==1): # truly 1d fiducial power spec (by this point, even CAMB-like shapes have been reshuffled)
                self.resample_P_fid_on_grid()
            else:
                assert 1==0, "not yet implemented"
        
        # binning considerations
        # OK FOR LINEARLY SPACED BINS
        # bin_denom=2.2
        # OK FOR LINEARLY SPACED BINS
        bin_denom=10
        if Nkperp==0:
            Nkperp=int(Nxy/bin_denom)
        if Nkpar==0:
            Nkpar=int(Nz/bin_denom)
        self.Nkperp=Nkperp # for power spec binning
        self.Nkpar=Nkpar
        self.kmax_box_xy= pi/self.Deltaxy
        self.kmax_box_z=  pi/self.Deltaz
        self.kmin_box_xy= twopi/self.Lxy
        self.kmin_box_z=  twopi/self.Lz
        
        # voxel grids for cyl binning
        if (self.Nkpar is not None and self.Nkpar!=0 and Nxy>1): # first two conditions: 3D box: make sure you don't intend to bin spherically
                                                                 # last condition: intend to create a 1D box
            # kperpbins=np.linspace(0,self.kmax_box_xy, self.Nkperp+1)
            # bin_width=kperpbins[1]-kperpbins[0]
            # self.kperpbins=kperpbins +0.5*bin_width
            
            # kparbins=np.linspace(0,self.kmax_box_z-self.kmin_box_z, self.Nkpar+1)
            # bin_width=kparbins[1]-kparbins[0]
            # self.kparbins=kparbins +0.5*bin_width

            # kperpbins=np.logspace(np.log10(self.kmin_box_xy.value),np.log10(self.kmax_box_xy.value),self.Nkperp+1)*self.kmin_box_xy.unit
            kperpbins=np.log(np.linspace(np.exp(self.kmin_box_xy.value),np.exp(self.kmax_box_xy.value),self.Nkperp+1))*self.kmin_box_xy.unit
            self.kperpbins=kperpbins

            # kparbins=np.logspace(np.log10(self.kmin_box_z.value),np.log10(self.kmax_box_z.value),self.Nkpar+1)*self.kmin_box_z.unit
            kparbins=np.log(np.linspace(np.exp(self.kmin_box_z.value),np.exp(self.kmax_box_z.value),self.Nkpar+1))*self.kmin_box_z.unit
            self.kparbins=kparbins

            print("kperpbins=",kperpbins)
            print("kparbins=",kparbins)
            
            self.kperpbins_grid,self.kparbins_grid=np.meshgrid(self.kperpbins,self.kparbins, indexing="ij")
            self.kperpbins_cartgrid,self.kparbins_cartgrid=np.meshgrid(self.kperpbins,self.kparbins, indexing="xy")
        
            self.bins_to_use=[self.kperpbins.value,self.kparbins.value]
            self.coords_to_use=[kperpgrid3_flat.value,kpargrid3_flat.value]

        else: # calling them perp bins for class reasons but they are just sph
            kmax_box=np.max([self.kmax_box_xy.value,self.kmax_box_z.value])/self.length_unit # ignore the voxels outside the sphere that is contained by the box's larger axis but probably exceeds its smaller axis
            Nbins= self.Nkperp if Nxy>1 else self.Nkpar
            
            kperpbins=np.linspace(0,kmax_box, Nbins+1)
            bin_width=kperpbins[1]-kperpbins[0]
            self.kperpbins=kperpbins +0.5*bin_width

            self.kparbins=None
            self.Nkpar=0

            self.bins_to_use=[self.kperpbins.value]
            self.coords_to_use=self.kmag_grid_centre_flat.value
            
        # tapering/apodization
        apodization_xy=np.ones(self.Nxy)
        apodization_z=np.ones(self.Nz)
        fftshift_axes=()
        if transverse_apo:
            apodization_xy=Blackman_Harris_safe_for_FFT(Nxy)
            fftshift_axes=(0,1)
        if LoS_apo:
            apodization_z= Blackman_Harris_safe_for_FFT(Nz) # confirmed to be centre-, not corner-origin
            fftshift_axes+=(2,)
        if self.Nz>1:
            apodization_xxx,apodization_yyy,apodization_zzz=np.meshgrid(apodization_xy,apodization_xy,apodization_z, indexing="ij")
            apodization_xyz_product=apodization_xxx*apodization_yyy*apodization_zzz
        else:
            apodization_xx,apodization_yy=np.meshgrid(apodization_xy,apodization_xy,indexing="ij")
            apodization_xyz_product=apodization_xx*apodization_yy
        self.apodization_xyz_centre=apodization_xyz_product

        # beams
        MMuse=np.ones((self.Nxy,self.Nxy,self.Nz))
        self.MM=None
        if MM is not None:
            self.MM=MM
            MMuse=MM
            if MM2 is not None:
                MMuse=MM2

            if MM.ndim==4:
                self.Nij=MM.shape[0]
            else:
                self.Nij=1

        effective_volume=np.sum((self.apodization_xyz_centre*MMuse)**2*self.d3r)
        self.estimator_denom=effective_volume
        
        # strictness control for Monte Carlos
        self.frac_tol=frac_tol
        self.N_realizations=int(np.round(self.frac_tol**-2))

        # P_MC_complete interpolation bins
        self.kperpbins_interp=kperpbins_interp
        self.kparbins_interp=kparbins_interp

        # realization, averaging, and interpolation placeholders if no prior info
        self.P_unbinned_running_sum=np.zeros(self.box_shape)*self.power_unit
        self.P_interp=None
        self.MC_not_complete=None
        if self.Nkpar>0 and self.Nkpar is not None:
            self.N_cumul=np.zeros((self.Nkperp,self.Nkpar))
        else:
            self.N_cumul=np.zeros((self.Nkperp,))

    def resample_P_fid_on_grid(self): # resample a 1D power spec on a 3D grid. to break these symmetries, you can do a bit of reverse-engineering: do what you want to the box -> update the T_pristine attribute -> form a power spec using the same cosmo_stats object -> save that unbinned power spec as P_fid_grid -> continue with your Monte Carlo or whatever
        assert(len(self.k_fid)==len(self.P_fid) or len(self.k_fid)==len(self.P_fid.T))
        sort_array=np.argsort(self.kmag_grid_corner_flat)
        kmag_grid_corner_flat_sorted=self.kmag_grid_corner_flat[sort_array]
        P_fid_flattened_box=np.zeros(self.Nxy**2*self.Nz)
        interpolator=RGI((self.k_fid.value,),self.P_fid.value,method="cubic",
                          bounds_error=False,fill_value=None)
        P_fid_flattened_box[sort_array]=interpolator(kmag_grid_corner_flat_sorted.value[:,None])
        P_fid_box=np.reshape(P_fid_flattened_box,self.box_shape,order="C")
        P_fid_box[P_fid_box<0]=0.
        P_fid_box[np.isnan(P_fid_box)]=0.

        FoG_modulation=1.
        if self.FoG:
            alpha_FoG=1 # what CHIME 2026 uses 
            sigma_FoG=(1.93-1.48*(self.z_ctr-1)+0.81*(self.z_ctr-1)**2)*self.h.value # cf. eq. 11 of the CHIME/cosmology 2026 interpretation paper
            D_FoG_HI=1/(1+ 0.5*(self.kmu*alpha_FoG*sigma_FoG)**2 ) # cf. eq. 10 of the CHIME/cosmology 2026 interpretation paper
            FoG_modulation=D_FoG_HI**2
            FoG_modulation=1 # overridden for now
        self.P_fid_box=P_fid_box*FoG_modulation
            
    def generate_P(self,T_use=None): # from a box of temperature field values
        if T_use is None:            # establish common string flags
            if self.MM is None:
                T_use="pristine"
            else:
                T_use="beam"
        if (T_use.lower()=="beam"):  # do the correct thing based on the updated string flag
            T_use=None
            if self.T_with_beam is None:
                if self.T_pristine is None:
                    raise ValueError("T_with_beam is None, but it also cannot be formed because the T_pristine from which it needs to be formed is also None")
                else:
                    self.T_with_beam=self.T_pristine*self.MM
            T_use=self.T_with_beam
        elif T_use.lower()=="pristine":
            T_use=self.T_pristine
        else:
            raise ValueError("invalid state of box beam knowledge. try again with pristine or beam!")
        T_use=T_use.to(u.mK)

        # print("T_use is T_pristine? T_use is T_with_beam?",np.all(T_use==self.T_pristine),np.all(T_use==self.T_with_beam)) # logic branching check
        T_effective=T_use*self.apodization_xyz_centre
        T_tilde=fftshift( fftn( 
                                ifftshift(T_effective)*self.d3r,
                                s=self.box_shape, axes=self.transform_axes, norm="backward"        
                              ) 
                        ) # centre-origin
        modsq_T_tilde=np.abs(T_tilde)**2 *self.temp_unit**2*self.length_unit**6
        # self.P_numerator=modsq_T_tilde

        P_unbinned=modsq_T_tilde/self.estimator_denom

        self.P_unbinned=P_unbinned # centre-origin
        self.P_unbinned_running_sum+=P_unbinned

    def bin_power(self,power_to_bin=None):
        if power_to_bin is None:
            power_to_bin=self.P_unbinned
        power_to_bin_flat=np.reshape(power_to_bin,(self.Nxy**2*self.Nz,))

        P_binned=binned_statistic_dd(sample=self.coords_to_use, values=power_to_bin_flat,
                                     bins=self.bins_to_use, statistic="mean").statistic
        
        N_cumul= binned_statistic_dd(sample=self.coords_to_use, values=power_to_bin_flat,
                                     bins=self.bins_to_use, statistic="count").statistic

        P_binned[np.isnan(P_binned)]=0.
        self.P_binned=P_binned
        N_cumul[np.isnan(N_cumul)]=0.
        self.N_cumul=N_cumul
    
    def generate_GRF(self): # Gaussian random field realization consistent with a power spectrum of choice
        assert self.Nkperp<self.Nxy, "Nxy should be >= Nkperp"
        assert self.Nkpar<self.Nz, "Nz should be >= Nkpar"
        P_fid_box_use=self.P_fid_box

        sigmas=np.sqrt(self.physical_volume*P_fid_box_use/2.) # from inverting the estimator equation and turning variances into std devs
        
        # scipy irfftn puts all the variance into the real component of the half-axis slice of the last axis it transforms in the box. I need to anticipate this by giving those voxels' real components all the variance! (Nothing will be overcounted because the imag part is thrown away)
        transverse=tuple(slice(0,l) for l in self.box_shape[:-1])
        sigmas[transverse + (slice(0,1),)               # union of all transverse voxels and 0th slice of last axis (in Fourier terms, the fundamental)
                                          ]*=np.sqrt(2) # zero mode always needs the adjustment
        if self.box_shape[-1]%2==0: # when your last axis has an even number of voxels...
            half_axis=self.box_shape[-1]//2
            sigmas[transverse + (slice(half_axis,half_axis+1),)               # union of all transverse voxels and halfway along the last axis (in Fourier terms, the Nyquist mode)
                                                                ]*=np.sqrt(2) # the Nyquist mode also needs the adjustment
        sigmas[self.kmag_grid_for_comparison==0.]=0. # enforce zero-mean. This point is self-conjugate anyway!!
        T_tilde_Re,T_tilde_Im=self.rng.normal(loc=0.*sigmas,scale=sigmas,size=np.insert(sigmas.shape,0,2)) # corner-origin
        T_tilde=T_tilde_Re+1j*T_tilde_Im # defer Hermitian symmetry enforcement to irfftn 
        if self.wedge_cut:
            T_tilde[self.voxels_in_wedge_corner]=0.

        T=fftshift(irfftn(T_tilde*self.d3k.value,
                          s=self.box_shape,
                          axes=self.transform_axes,
                          norm="forward"))/self.iftnorm*self.temp_unit # centre-origin

        # print("before layering foregrounds: np.std(T) =",np.std(T))
        if self.fg_box is not None: # layer on foregrounds
            # print("entered the branch to layer foregrounds")
            T+=self.fg_box
        # print("after layering foregrounds (if applicable): np.std(T) =",np.std(T))

        self.T_pristine=T
        if self.MM is not None: # apply instrument response
            # print("forming T_with_beam")
            self.T_with_beam=self.T_pristine*self.MM

    def power_Monte_Carlo(self,interfix:str=""): # since box generation is not deterministic
        self.MC_not_complete=True
        if self.MM is None:
            T_use="pristine"
        else: 
            T_use="beam"
        i=0

        t0=time.time()
        for i in tqdm(range(self.N_realizations)):
            self.generate_GRF()
            self.generate_P(T_use=T_use)
            ti=time.time()
            if ((ti-t0)>3600): # actually save the realizations every hour
                np.save("P_"+interfix+"_MC_incomplete.npy",self.P_unbinned_running_sum.value/i)
                t0=time.time()

        P_unbinned_MC_complete=self.P_unbinned_running_sum/self.N_realizations
        self.P_unbinned_MC_complete=P_unbinned_MC_complete
        self.bin_power(power_to_bin=P_unbinned_MC_complete)
        P_binned_MC_complete=self.P_binned
        self.P_binned_MC_complete=P_binned_MC_complete*self.power_unit

        self.N_per_realization=self.N_cumul/self.N_realizations

    def interpolate_P(self,use_P_fid:bool=False):
        if use_P_fid:
            self.P_MC_complete=self.P_fid
        else:
            if (self.P_MC_complete is None):
                print("WARNING: P_MC_complete DNE yet. \nAttempting to calculate it now...")
                self.power_Monte_Carlo()
            if (self.kperpbins_interp is None):
                raise ValueError("not enough info")

        if (self.kparbins_interp is not None):
            kpar_have_lo=  self.kperpbins[0]
            kpar_have_hi=  self.kperpbins[-1]
            kperp_have_lo= self.kparbins[0]
            kperp_have_hi= self.kparbins[-1]

            kpar_want_lo=  self.kperpbins_interp[0]
            kpar_want_hi=  self.kperpbins_interp[-1]
            kperp_want_lo= self.kparbins_interp[0]
            kperp_want_hi= self.kparbins_interp[-1]

            if (kpar_want_lo<kpar_have_lo):
                extrapolation_warning("low kpar",   kpar_want_lo,  kpar_have_lo)
            if (kpar_want_hi>kpar_have_hi):
                extrapolation_warning("high kpar",  kpar_want_hi,  kpar_have_hi)
            if (kperp_want_lo<kperp_have_lo):
                extrapolation_warning("low kperp",  kperp_want_lo, kperp_have_lo)
            if (kperp_want_hi>kperp_have_hi):
                extrapolation_warning("high kperp", kperp_want_hi, kperp_have_hi)
            modes_defined_at=(self.kperpbins_grid,self.kparbins_grid)
            modes_to_eval_at=(self.kperp_interp_grid,self.kpar_interp_grid).T
        else:
            k_have_lo=self.kperpbins[0]
            k_have_hi=self.kperpbins[-1]
            k_want_lo=self.kperpbins_interp[0]
            k_want_hi=self.kperpbins_interp[-1]
            if (k_want_lo<k_have_lo):
                extrapolation_warning("low k",k_want_lo,k_have_lo)
            if (k_want_hi>k_have_hi):
                extrapolation_warning("high k",k_want_hi,k_have_hi)
            modes_defined_at=(self.kperpbins.value,)
            modes_to_eval_at=(self.kperpbins_interp.value,)
        P_interpolator=RGI(modes_defined_at,self.P_MC_complete,
                           bounds_error=self.avoid_extrapolation,fill_value=None)
        P_interp=P_interpolator(modes_to_eval_at)
        if self.kparbins_interp is not None:
            P_interp=P_interp.T # anticipate the RGI behaviour
        self.P_interp=P_interp
####################################################################################################################################################################################################################################

def beam_type_distribution(N_NS,N_EW,N_types,distribution="random",frame_width=2):
    N_ant=N_NS*N_EW
    print("beam_type_distribution: N_types=",N_types)
    if N_types>0:
        rng=np.random.default_rng()
        if distribution=="random":
            synthesized_beam_types=rng.integers(0,N_types,size=(N_ant,))
        elif distribution=="corner":
            if N_types!=4:
                raise ValueError("conflicting info") # in order to use corner systematics layout, you need four beam types
            synthesized_beam_types=np.zeros((N_NS,N_EW),dtype=np.int32)
            half_NS=N_NS//2
            half_EW=N_EW//2
            synthesized_beam_types[:half_NS,half_EW:]=1
            synthesized_beam_types[half_NS:,:half_EW]=2
            synthesized_beam_types[half_NS:,half_EW:]=3 # the quarter of the array with no explicit overwriting keeps its idx=0 (as necessary)
        elif distribution=="column":
            synthesized_beam_types=np.zeros((N_NS,N_EW),dtype=np.int32)
            if N_types>1:
                types_iterable=np.arange(1,N_types)
                if N_types<N_EW:
                    for i in types_iterable:
                        synthesized_beam_types[:,i::N_types]=i
                else:
                    rest_of_types=np.arange(N_EW,N_types)
                    for i in rest_of_types:
                        synthesized_beam_types[::2,i::N_EW]=i
        elif distribution=="frame" or distribution=="hybrid":
            synthesized_beam_types=np.zeros((N_NS,N_EW),dtype=np.int8)
            if N_types>1: # stricter threshold for this case based on where the random numbers come from
                sh=synthesized_beam_types.shape
                sz=synthesized_beam_types.size
                sz_ind=np.arange(sz)
                sz_ind_rectangular=sz_ind.reshape(sh)
                part_of_frame=~np.isin(sz_ind_rectangular, 
                                       sz_ind_rectangular[frame_width:-frame_width, 
                                                          frame_width:-frame_width])
                synthesized_beam_types[part_of_frame]=1
                N_in_frame=np.sum(synthesized_beam_types[part_of_frame])
                synthesized_beam_types[part_of_frame]=rng.integers(1,high=N_types,
                                                                  size=N_in_frame)

                if distribution=="hybrid": # implementándolo cómo efectivamente un subtype de the frame distribution
                    N_out_of_frame=N_ant-N_in_frame
                    subset_of_types=1+int(N_types//2)
                    synthesized_beam_types[~part_of_frame]=rng.integers(0,subset_of_types,size=(N_out_of_frame,))

        else:
            raise ValueError("beam distribution pattern not yet implemented")
        
        synthesized_beam_types=np.reshape(synthesized_beam_types,(N_ant,),order="C")
    else:
        synthesized_beam_types=np.zeros(N_ant,dtype=np.float64)

    # if full CHORD, mask out the 528-512=14 antennas that aren't actually being constructed -> masking antennas here ensures compatibility with the beam synthesis code
    if N_NS*N_EW==528: # proxy for "have all the calculations so far been using a 22x24 grid?"
        synthesized_beam_types=synthesized_beam_types[CHORD_antenna_mask_1d]
    weights=np.bincount(synthesized_beam_types)/N_ant
    return synthesized_beam_types,weights

"""
this class helps compute numerical windowing boxes for brightness temp boxes resulting
from beams that have the flexibility to differ on a per-antenna basis.
"""

def tri(N):
    cumulative=1 # handle the 0 case outside the loop
    for i in range(1,N+1):
        cumulative+=i*(i-1)
    return cumulative

class simulate_array(beam_effects): # developed with rectangular arrays in mind
    def __init__(self,
                 array_version:str="full",                                         # run a simulation for full or pathfinder CHORD?
                 b_NS:float=b_NS,b_EW:float=b_EW,                                  # N-S and E-W baseline lengths (m)
                 offset_rad:float=def_offset,                                      # (astropy-unitless because this class expects rad, which I prefer to handle manually) CHORD is aligned with magnetic, not geographical north, so, when mathematically constructing the uv coverage, rotate the rectangular array grid
                 observing_dec:float=def_observing_dec,                            # declination to observe at (º)
                 N_timesteps:float=def_N_timesteps, N_hrs=hrs_per_night,           # number of timesteps in rotation synthesis
                 nu_ctr:float=nu_HI_z0,                                            # central frequency of the survey of interest
                 Delta_nu:float=CHORD_channel_width_MHz,                           # channel width in frequency (MHz)
                 transverse_half_angle=flat_enough,
                 distribution:str="random",                                        # distribution of per-antenna systematics. the options I've encoded for now are random, column, corner, frame, and hybrid based on where the fiducial beam types are placed within the array
                 evolution_threshold:float=def_evolution_threshold,  # max \delta z/z you will tolerate for the survey of interest and still consider the box close enough to coeval
                 weighting="uniform", Npix:int=def_PA_N_grid_pix,

                 sub_ensemble_of_CST_beams=None,                                   # array-like with shape (N_CST_types, N_pointing_errors+1, N_CST_xy, N_CST_xy, N_CST_freqs)
                 CSTsynth_xy=np.array([0.,0.])*u.Mpc,CST_freqs=np.array([0.,0.])*u.MHz,                                       # domain of each CST box in the ensemble. this domain is currently assumed to be the same for each box (not very rigorous/robust, but in practice, if you're running a simulation for a given survey frequency, it would be fairly pathological/ unintuitive/ anti–Occam's razor to get these boxes from CST slices at different frequencies. I guess the practical guidance/takeaway here is that my initial implementation will not support getting different boxes from different CST box resolutions)
                 supplementary_name="" # literally just for the July 16th 2026 histogram validation
                 ): 
        # array and observation geometry
        self.N_timesteps=N_timesteps
        self.distribution=distribution
        self.evolution_threshold=evolution_threshold
        self.Delta_nu=Delta_nu
        N_NS=N_NS_full
        N_EW=N_EW_full
        self.DRAO_lat=DRAO_lat
        if (array_version=="pathfinder"):
            N_NS=N_NS//2
            N_EW=N_EW//2
        N_ant=N_NS*N_EW # gets overwritten later if necessary
        N_bl=N_ant*(N_ant-1)//2 # idem
        self.nu_ctr_MHz=nu_ctr.to(u.MHz)
        self.nu_ctr_Hz=nu_ctr.to(u.Hz)
        self.N_hrs=N_hrs
        
        # antenna positions xyz
        antennas_EN=np.zeros((N_ant,2))
        for i in range(N_NS):
            for j in range(N_EW):
                antennas_EN[i*N_EW+j,:]=[j*b_EW.value,i*b_NS.value]
        antennas_EN-=np.mean(antennas_EN,axis=0) # centre the Easting-Northing axes in the middle of the array
        try:
            offset_rad.to(u.rad)
        except:
            offset_rad=offset_rad*u.rad
        offset_from_latlon_rotmat=np.array([[np.cos(offset_rad),-np.sin(offset_rad)],
                                            [np.sin(offset_rad), np.cos(offset_rad)]]) # use this rotation matrix to adjust the NS/EW-only coords
        for i in range(N_ant):
            antennas_EN[i,:]=np.dot(antennas_EN[i,:].T,offset_from_latlon_rotmat)
        dif=antennas_EN[0,0]-antennas_EN[0,-1]+antennas_EN[0,-1]-antennas_EN[-1,-1]
        up=np.reshape(2+(-antennas_EN[:,0]+antennas_EN[:,1])/dif, (N_ant,1), order="C") # eyeballed ~2 m vertical range that ramps ~linearly from a high near the NW corner to a low near the SE corner
        antennas_ENU=np.hstack((antennas_EN,up))
        if N_ant==528: # another step of post-facto gap masking
            antennas_ENU=antennas_ENU[CHORD_antenna_mask_1d,:]
            N_ant=512
            N_bl=N_ant*(N_ant-1)//2

            try:
                observing_dec.to(u.rad)
            except:
                observing_dec=observing_dec*u.rad
        zenith=np.array([np.cos(observing_dec),0,np.sin(observing_dec)]) # Jon math
        east=np.array([0,1,0])
        north=np.cross(zenith,east)
        lat_mat=np.vstack([north,east,zenith])
        antennas_xyz=antennas_ENU@lat_mat.T
        
        # line-of-sight quantities
        bandwidth_MHz=self.nu_ctr_MHz*evolution_threshold
        halfbandwidth=bandwidth_MHz/2
        freq_lo=self.nu_ctr_MHz-halfbandwidth
        freq_hi=self.nu_ctr_MHz+halfbandwidth

        surv_channels_MHz, N_chan, _, comoving_ctr, _, _, _, _, flat_sky_centred = discretize_LoS(freq_lo,freq_hi,self.Delta_nu)

        print("simulate_array.__init__: bandwidth_MHz,self.Delta_nu,N_chan=",bandwidth_MHz,self.Delta_nu,N_chan)
        self.N_chan=N_chan
        self.surv_channels_MHz=surv_channels_MHz # decreasing
        self.flat_sky_centred=flat_sky_centred
        surv_channels_Hz=surv_channels_MHz.to(u.Hz) # still decreasing
        surv_wavelengths=c/surv_channels_Hz # increasing
        self.surv_wavelengths=surv_wavelengths.decompose()
        self.comoving_ctr=comoving_ctr
        self.lambda_obs=surv_wavelengths[0]

        # helper args
        self.CSTsynth_xy=CSTsynth_xy
        self.Deltaxy=CSTsynth_xy[1]-CSTsynth_xy[0]
        N_CSTsynth_xy=len(CSTsynth_xy)
        self.CST_freqs=CST_freqs
        self.CST_deltanu=CST_freqs[1]-CST_freqs[0]
        self.N_CSTsynth_xy=N_CSTsynth_xy
        self.N_CST_freqs=len(CST_freqs)
        self.CST_freqs_obs_units=self.CST_freqs.to(u.Hz)
        self.CST_deltanu_obs_units=self.CST_deltanu.to(u.Hz)

        # beam synthesis numerics
        self.weighting=weighting
        self.Npix=Npix

        print("sub_ensemble_of_CST_beams[1].shape =",sub_ensemble_of_CST_beams[1].shape)
        print("sub_ensemble_of_CST_beams[1].ndim =",sub_ensemble_of_CST_beams[1].ndim)
        if sub_ensemble_of_CST_beams[1].ndim<5: # can't use .ndim because it doesn't behave well for the inhomog arrays of the else
            print("simulate_array received only a !fiducial! beam box")
            fidu_box=sub_ensemble_of_CST_beams
            self.all_boxes=np.expand_dims(sub_ensemble_of_CST_beams,axis=0)
            N_total_beam_types=1
            self.N_total_beam_types=1
        else:
            print("simulate_array received both !fiducial and systematic-laden! beam boxes")
            fidu_box,syst_boxes=sub_ensemble_of_CST_beams # should be unpackable into two arrays:
            assert fidu_box.ndim==3 and syst_boxes.ndim==5 # one box and one "2D array of 3D boxes"
            self.N_CST_types,N_max_pointing_errors,_,_,_=syst_boxes.shape
            self.N_max_pointing_errors=N_max_pointing_errors-1 # based on how I formed it

            # figure out the actual number of beam types and store the beam types as a list of boxes, not 2D array of boxes + standalone box
            # THIS ITERATION BEING BROKEN IS WHAT'S CAUSING MY IDENTICAL FIDU/SYST SYNTHESIZED BEAM OPERATORS 15.10.2026
            N_pointing_errors_per_CST_case=np.zeros(self.N_CST_types,dtype=int)
            nnn=1 # need to start at 1 because of the fidu box!!!!!!!!!
            all_boxes=[fidu_box]
            for i in range(self.N_CST_types):
                print("simulate_array.__init__: i=",i)
                nnn+=1 # Oct 17th I think this will make my max N pb types tally make more sense
                all_boxes.append(syst_boxes[i,0,:,:,:])
                for j in range(1,self.N_max_pointing_errors):
                    print("simulate_array.__init__: j=",j)
                    box_to_add=syst_boxes[i,j,:,:,:]
                    if not np.all(np.isclose(box_to_add,0.)): # NEW
                        print("augmenting size of CST ensemble!")
                        N_pointing_errors_per_CST_case[i]=j # only the (j-1)st case is meaningful, but that is in zero-based indexing, not one-based counting.
                        all_boxes.append(box_to_add)
                        nnn+=1
                    else:
                        print("skipping")
            self.N_pointing_errors_per_CST_case=N_pointing_errors_per_CST_case
            N_total_beam_types=nnn
            self.N_total_beam_types=N_total_beam_types

            all_boxes=np.asarray(all_boxes)
            print("simulate_array.__init__: all_boxes.shape=",all_boxes.shape)
            self.all_boxes=all_boxes
        self.pb_types,self.weights=beam_type_distribution(N_NS,N_EW,N_total_beam_types, distribution=self.distribution)
        print("np.max(self.pb_types) =",np.max(self.pb_types))
        if self.N_total_beam_types>1:
            self.N_baseline_classes=self.N_total_beam_types*(self.N_total_beam_types-1)
            print("np.all(all_boxes[0]==all_boxes[1]) ?",np.all(all_boxes[0]==all_boxes[1]))
        else:
            self.N_baseline_classes=1
        print("N total beam types, N baseline classes = ",self.N_total_beam_types,self.N_baseline_classes)

        # ungridded instantaneous uv-coverage (baselines in xyz)
        # second use of the loop: iterate over baselines to make arrays of beam type indices     
        uvw_inst=np.zeros((N_bl,3))
        indices_of_constituent_ant_pb_types=np.zeros((N_bl,2))
        k=0
        for i in range(N_ant):
            for j in range(i+1,N_ant):
                uvw_inst[k,:]=antennas_xyz[i,:]-antennas_xyz[j,:]
                indices_of_constituent_ant_pb_types[k]=[self.pb_types[i],self.pb_types[j]]
                k+=1

        baseline_lengths=np.linalg.norm(uvw_inst,axis=1)
        uvw_inst=np.vstack((uvw_inst,-uvw_inst))
        self.uvw_inst=uvw_inst
        indices_of_constituent_ant_pb_types=np.vstack((indices_of_constituent_ant_pb_types,indices_of_constituent_ant_pb_types)) # get the opposite-permutation baselines basically for free
        self.indices_of_constituent_ant_pb_types=indices_of_constituent_ant_pb_types
        self.N_baselines=indices_of_constituent_ant_pb_types.shape[0]
        print("computed ungridded instantaneous uv-coverage")

        np.save("uvw_inst_"+supplementary_name+".npy",uvw_inst) # for the baseline type vs length histogram
        np.save("pb_types_"+supplementary_name+".npy",indices_of_constituent_ant_pb_types) # for the baseline type vs length histogram

        # rotation-synthesized uv-coverage *******(N_bl,3,N_timesteps), accumulating xyz->uvw transformations at each timestep
        hour_angle_ceiling=np.pi*self.N_hrs/12
        hour_angles=np.linspace(0,hour_angle_ceiling,self.N_timesteps)
        thetas=hour_angles.value*15*np.pi/180*u.rad # don't use built-in astropy conversions for this because it won't realize my hr<->rad conversion is about the rotation rate of the earth
        self.thetas=thetas

        try:
            observing_dec.to(u.rad)
        except:
            observing_dec=observing_dec*u.rad
        zenith=np.array([np.cos(observing_dec),0,np.sin(observing_dec)]) # Jon math redux
        east=np.array([0,1,0])
        north=np.cross(zenith,east)
        project_to_dec=np.vstack([east,north])

        uv_synth=np.zeros((2*N_bl,2,self.N_timesteps)) # N_baselines, u and v, N_timesteps
        for i,theta in enumerate(thetas): # thetas are the rotation synthesis angles (converted from hr. angles using 15 deg/hr rotation rate)
            accumulate_rotation=np.array([[ np.cos(theta),np.sin(theta),0],
                                          [-np.sin(theta),np.cos(theta),0],
                                          [ 0,            0,            1]])
            uvw_rotated=uvw_inst@accumulate_rotation
            uv_projected=uvw_rotated@project_to_dec.T
            uv_synth[:,:,i]=uv_projected/self.lambda_obs
        self.uv_synth=uv_synth # units are wavelengths
        print("synthesized rotation")

        theta_ext=2*transverse_half_angle
        deltauv=1/theta_ext
        Luv=deltauv*Npix
        if np.max(np.abs(uv_synth))>Luv/2:
            print("\nWARNING: the uv extent that follows from the chosen Npix and transverse half-angle is too\nconstrained to fit all baselines of the array simulated here = this info gets discarded\n")
        self.Luv=Luv
        self.CSTsynth_xy=theta_ext*self.comoving_ctr*fftshift(fftfreq(Npix))

        uvbins_use=Luv*fftshift(fftfreq(Npix))
        uvbins_use=np.concatenate([uvbins_use,[uvbins_use[-1]+deltauv]])
        self.uvbins_use=uvbins_use
        self.d2u=deltauv**2

        self.Nij=np.sum(tri(self.N_total_beam_types))

    def calc_uv_slice(self):
        PSF_slice=np.zeros((self.Nij,self.Npix,self.Npix))
        primary_beam_slice=np.zeros((self.Nij,self.Npix,self.Npix))
        N_tot=self.N_baselines*self.N_timesteps
        sampling_function,_,_=np.histogram2d(np.reshape(self.uv_synth[:,0,:],N_tot,order="C"),
                                              np.reshape(self.uv_synth[:,1,:],N_tot,order="C"),
                                              bins=self.uvbins_use)
        adjust_weights=np.ones((self.Npix,self.Npix))
        adjust_weights[sampling_function!=0]=sampling_function[sampling_function!=0]
        k=0
        mid=self.all_boxes.shape[-1]//2
        for i in range(self.N_total_beam_types):
            type_i=self.pb_types[i]
            for j in range(i+1):
                type_j=self.pb_types[j]

                here=(self.indices_of_constituent_ant_pb_types[:,0]==i
                        )&(self.indices_of_constituent_ant_pb_types[:,1]==j
                           )|(self.indices_of_constituent_ant_pb_types[:,0]==j
                                )&(self.indices_of_constituent_ant_pb_types[:,1]==i) # self.indices_of_constituent_ant_pb_types is (N_bl,2)
                u_here=self.uv_synth[here,0,:] # [N_bl,2,N_hr_angles]
                v_here=self.uv_synth[here,1,:]
                N_bl_here,N_hr_angles_here=u_here.shape # (N_bl,N_hr_angles)
                N_here=N_bl_here*N_hr_angles_here
                reshaped_u=np.reshape(u_here,N_here,order="C")
                reshaped_v=np.reshape(v_here,N_here,order="C")
                sampling_ij,_,_=np.histogram2d(reshaped_u,reshaped_v,bins=self.uvbins_use) # naïve gridding kernel
                comb=np.nonzero(sampling_ij) # uv grid points where there are baseline(s)
                if self.weighting=="custom":
                    sampling_ij[comb]=1/sampling_ij[comb]
                elif self.weighting=="uniform": # (DEFAULT) I'm kind of oversubscribing this concept here because I have multiple beam types, but I use the weights to make things less bad
                    sampling_ij/=adjust_weights
                elif self.weighting!="natural":
                    raise ValueError("unknown uv plane weighting scheme")
                PSF_ij=fftshift(irfftn(ifftshift(sampling_ij)*self.d2u, # irfftn silently discarding imag part of symmetry slices of the last transformed axis is not a problem here because the uv slices in question are entirely real-valued
                                       norm="forward",s=(self.Npix,self.Npix))) # I *DON'T* need a /(2pi)**2 because this uses the other Fourier convention
                LoS_1st,LoS_2nd=np.argsort(np.abs(self.nu_obs-self.CST_freqs_obs_units))[:2]
                # LoS_1st,LoS_2nd=0,1 # USE THIS VERSION FOR TESTS IN THE ACHROMATIC BEAM LIMIT
                LoS_1st,LoS_2nd=mid,mid+1 # USE THIS VERSION FOR CST-BYPASSING FREQUENCY DEPENDENCE
                weight_1st=np.abs(self.nu_obs-self.CST_freqs_obs_units[LoS_1st])/self.CST_deltanu_obs_units
                weight_2nd=np.abs(self.nu_obs-self.CST_freqs_obs_units[LoS_2nd])/self.CST_deltanu_obs_units
                primary_beam_i=self.all_boxes[type_i,:,:,LoS_1st]*weight_1st + self.all_boxes[type_i,:,:,LoS_2nd]*weight_2nd
                primary_beam_j=self.all_boxes[type_j,:,:,LoS_1st]*weight_1st + self.all_boxes[type_j,:,:,LoS_2nd]*weight_2nd
                N_problematic1=np.sum(primary_beam_i*primary_beam_j<0)
                N_problematic2=np.sum(np.isnan(primary_beam_i*primary_beam_j))
                problematic3=np.max(primary_beam_i*primary_beam_j)
                if N_problematic1>0 or N_problematic2>0 or problematic3<=0:
                    print("N negative,nan beam product entries; max is =",N_problematic1, N_problematic2, problematic3)
                assert (N_problematic1==0), "all entries of the product of beams must be nonnegative"
                assert (N_problematic2==0), "all entries of the product of beams must be non-nan"
                assert (problematic3>0), "max of the product of beams must be positive"
                primary_beam_ij=np.sqrt(primary_beam_i*primary_beam_j) # geo mean of the beams of this baseline's two constituent antennas. still on initial CST grid
                primary_beam_ij/=np.max(primary_beam_ij) # beam should already be peak-normalized, pero mejor asegurarse que no haya nada raro... for example, a 2-3-pixel offset in the peak location
                PSF_slice[k,:,:]=PSF_ij
                primary_beam_slice[k,:,:]=primary_beam_ij
                k+=1

        N_slice_nans=np.sum(np.isnan(primary_beam_slice))
        N_slice_infs=np.sum(np.isinf(primary_beam_slice))
        if N_slice_nans>0 or N_slice_infs:
            print("simulate_array.calc_uv_slice: N nans,infs in primary_beam_slice =",N_slice_nans,N_slice_infs)
        return PSF_slice,primary_beam_slice

    def stack_to_box(self):
        if (self.nu_ctr_MHz.value<(350/(1-self.evolution_threshold/2)) or 
            self.nu_ctr_MHz>(nu_HI_z0/(1+self.evolution_threshold/2))):
            raise ValueError("{:6.2f} is out of bounds".format(self.nu_ctr_MHz))

        PSF_xyz=np.zeros((self.Nij,self.Npix,self.Npix,self.N_chan))
        A_xyz=np.zeros((self.Nij,self.Npix,self.Npix,self.N_chan))
                
        # Liu & Shaw Figure 12: scatter plot of \nu vs k-perp
        plt.figure()
        ax=plt.gca()
        Nuv=self.uv_synth.shape[0]
        one=np.ones(Nuv)
        baseline_colours=cmasher.take_cmap_colors("cmr.ember", Nuv, cmap_range=(0.,1.), return_fmt="hex")
        custom_cmap = mcolors.ListedColormap(baseline_colours)
        norm = mcolors.Normalize(vmin=0, vmax=100)
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=custom_cmap)
        skip=20000

        for i in tqdm(range(self.N_chan)): # rescale the uv-coverage to this channel's frequency
            self.uv_synth=self.uv_synth*self.lambda_obs/self.surv_wavelengths[i] # rescale according to observing frequency: multiply up by the prev lambda to cancel, then divide by the current/new lambda
            self.lambda_obs=self.surv_wavelengths[i] # update the observing frequency for next time
            # COMMENT OUT THE ABOVE TWO LINES FOR TESTS IN THE ACHROMATIC BEAM LIMIT
            nu_obs=c/self.lambda_obs
            self.nu_obs=nu_obs.decompose()

            PSF_xyz[:,:,:,i],A_xyz_i=self.calc_uv_slice() # compute this LoS slice's synthesized beam 
            A_xyz[:,:,:,i]=A_xyz_i
            assert np.sum(np.isnan(A_xyz_i))==0, "there need to be zero nans in A_xyz_i"    

            if i%10==0:
                obs_freq=c/self.surv_wavelengths[i]
                uv_to_scatter=self.uv_synth[:,:,0] # take just an instantaneous snapshot
                uv_norms=np.linalg.norm(uv_to_scatter,axis=1) # get the uv mag (proportional to k-perp)
                sorted_uv_norms=np.sort(uv_norms)
                ax.scatter(sorted_uv_norms[::skip],
                           obs_freq.decompose().value*one[::skip],
                           c=baseline_colours[::skip],rasterized=True) # it's just gonna look like a diagonal blob (hopefully)

        ### for the chromaticity-of-baselines figure ###
        plt.xlabel("projected uv")
        plt.ylabel("ν (MHz)")
        ax=plt.gca()
        cbar=plt.colorbar(mappable=mappable,ax=ax,label="proxy for baseline length")
        plt.title("chromaticity of baselines")
        plt.savefig("chromaticity_of_baselines.png")
        plt.close()
        assert np.sum(np.isnan(A_xyz))==0, "there need to be zero nans in A_xyz" # bizarre because this test keeps passing but the loop traversal keeps failing only for [3,0]

        MM=np.zeros((self.Npix,self.Npix,self.N_chan))
        # MMk=np.zeros((self.Nij,self.Npix,self.Npix,self.N_chan))
        ones_map=np.ones((self.Npix,self.Npix,self.N_chan))
        for k in tqdm(range(self.Nij)):
            Ak=A_xyz[k,:,:,:]
            PSFk=PSF_xyz[k,:,:,:]

            print("N nans in Ak =",np.sum(np.isnan(Ak)))
            FT_Aij_T1 = fftshift( fftn( ifftshift(Ak* ones_map* self.Deltaxy**2, axes=(0,1)),
                                        axes=(0,1), norm="backward" ),
                                   axes=(0,1) )
            Utilde_etc = PSFk * FT_Aij_T1
            operator_ij = fftshift( irfftn( ifftshift(Utilde_etc* self.d2u, axes=(0,1)),
                                            axes=(0,1), norm="forward", s=(self.Npix,self.Npix) ),
                                    axes=(0,1) )
            if np.any(np.isnan(Utilde_etc)):
                print("N nans in Utilde_etc =",np.sum(np.isnan(Utilde_etc)))
                masked_Utilde_etc=np.copy(Utilde_etc)
                masked_Utilde_etc[np.nonzero(np.isnan(Utilde_etc))]=-1
                comprehensive_slice_figure(np.abs(masked_Utilde_etc)**2,
                                           name="masked_Utilde_etc.png",
                                           title="Abs masked Utilde-etc.",
                                           cmap="twilight")
            if np.any(np.isnan(operator_ij)):
                print("N nans in operator_ij =",np.sum(np.isnan(operator_ij)))
                masked_operator_ij=np.copy(operator_ij)
                masked_operator_ij[np.nonzero(np.isnan(operator_ij))]=-1
                comprehensive_slice_figure(masked_operator_ij,
                                           name="masked_operator_ij.png",
                                           title="Masked operator ij",
                                           cmap="twilight")
            MM+= operator_ij

        # MM/=np.sum(MM) # volume-normalize so different MM have analogous effects?! (might need to turn this back on but so far it is a week-of-Sept-21st thing)
        self.MM=MM

        PSF_summed=np.sum(PSF_xyz,axis=0)
        print("nans, infs in PSF_summed? ",np.any(np.isnan(PSF_summed)),np.any(np.isinf(PSF_summed)))
        comprehensive_slice_figure(PSF_summed,
                                   norm=None,
                                   name="PSF_summed.png",
                                   title="PSF summed over ij",
                                   cmap=cmasher.horizon)
        print("nans, infs in MM?",np.any(np.isnan(MM)),np.any(np.isinf(MM)))
        comprehensive_slice_figure(MM,
                                   norm=None,
                                   name="MM.png",
                                   title="MM",
                                   cmap=cmasher.horizon)
        FFTMM01sq=np.abs(fftshift(fftn(ifftshift(MM,axes=(0,1)),
                                  axes=(0,1),
                                  norm="backward"),
                        axes=(0,1)))**2
        print("nans, infs in FFTM01sq?",np.any(np.isnan(FFTMM01sq)),np.any(np.isinf(FFTMM01sq)))
        comprehensive_slice_figure(FFTMM01sq,
                                   norm="log",
                                   name="FFTMM01_unnormalized.png",
                                   title="abs2 FFT(MM) over axes 0 and 1",
                                   cmap=cmasher.horizon)
        CSTsynth_xy_extent=np.max(self.CSTsynth_xy)-np.min(self.CSTsynth_xy)
        flat_sky_Delta_z=self.flat_sky_centred[-1]-self.flat_sky_centred[0]
        FFTMM_binner=cosmo_stats(CSTsynth_xy_extent,Lz=flat_sky_Delta_z,
                                 P_fid=FFTMM01sq*u.mK**2*u.Mpc**3, # hacky oversubscription pero si funciona...!
                                 nu_ctr=self.nu_ctr_MHz)
        FFTMM_binner.bin_power()
        binned_FFTMM=FFTMM_binner.P_binned
        cylext=[FFTMM_binner.kperpbins[0].value,FFTMM_binner.kperpbins[-1].value,
                FFTMM_binner.kparbins[0].value,FFTMM_binner.kparbins[-1].value]
        plt.figure()
        plt.imshow(binned_FFTMM.T,
                   origin="lower",
                   extent=cylext,
                   cmap=cmasher.ember)
        plt.xlabel("k$_\perp$ (1/Mpc)")
        plt.ylabel("k$_{||}$ (1/Mpc)")
        plt.title("binned synthesized beam operator")
        plt.savefig("FFT_MM_binned.png",dpi=500)
        plt.close()

        # generate a box of r-values (necessary for interpolation to survey domain in cosmo_stats as called by beam_effects)
        self.xy_vec=self.CSTsynth_xy
        self.z_vec=self.flat_sky_centred
        print("simulate_array.stack_to_box: z_vec min,max =",np.min(self.z_vec),np.max(self.z_vec))
####################################################################################################################################################################################################################################

class reconfigure_CST_beam(object):
    def __init__(self,
                 freq_lo:float=0.580*u.GHz,freq_hi:float=0.620*u.GHz, # low and high frequencies (MHz) for which to translate CST beams
                 delta_nu_CST:float=2e-5*u.GHz,                       # frequency spacing of the CST simulations to use to build up a picture of the beam
                 beam_sim_directory=None,                             # where to import CST beam files from
                 f_head:str="farfield_(f=",                           # beginning of CST beam file names
                 f_mid1:str=")_[1]",f_mid2:str=")_[2]",               # middle of CST beam file names. should include something to distinguish the two polarizations (expected but not strictly enforced... although there's no other part of the file name reading that currently anticipates differences in polarization)
                 f_tail:str="_efield.txt",                            # end of CST beam file names
                 box_outname:str="placeholder",                       # what to call the config space box of CST-informed beam values that results from a complete use of this class
                 Nxy:int=128,                                         # number of pixels per side of frequency slides (get one sky plane square per CST file)
                 transverse_half_angle=flat_enough,
                 multi_CST=True):                                     # set to False to go back to the file name construction order ok for the Jan-Apr 2026 CST
        self.beam_sim_directory=beam_sim_directory
        self.f_head=f_head
        self.f_mid1=f_mid1
        self.f_mid2=f_mid2
        self.f_tail=f_tail
        self.box_outname=box_outname
        self.multi_CST=multi_CST

        freq_hi=freq_hi.to(u.GHz)
        freq_lo=freq_lo.to(u.GHz)
        delta_nu_CST=delta_nu_CST.to(u.GHz)

        freqs_GHz, \
        Nfreqs, _, comoving_middle, \
        _, \
        xis, self.CST_z_vec, \
        _, _, = discretize_LoS(freq_lo,freq_hi,delta_nu_CST)

        freqs=freqs_GHz.to(u.MHz) # descending; MHz
        self.freqs=freqs
        self.Nfreqs=Nfreqs
        xis=Quantity(xis) # for the typical coeval approximation
        self.xis=xis

        if beam_sim_directory is None:
            print("Do you really mean to attempt CST imports from the working directory?")

        L_xy=2*transverse_half_angle*comoving_middle
        xy_for_box=L_xy*fftshift(fftfreq(Nxy))
        self.xy_for_box=xy_for_box
        self.Nxy=Nxy
        self.xx_grid,self.yy_grid=np.meshgrid(xy_for_box,xy_for_box, indexing="ij") # config space points of interest for the slice (guided by the transverse extent of the eventual config-space box)
        freq_names=np.zeros(Nfreqs,dtype="U6") # store the GHz CST frequencies as strings of the format that Aditya's sims use
        for i,freq in enumerate(freqs_GHz):
            freq_name=f"{freq:.4f}" # round to four decimal places and convert to string
            if multi_CST: # do not strip trailing zeros because of how those file names are formatted
                freq_names[i]=freq_name
            else:
                freq_names[i]=freq_name.rstrip("0") # strip trailing zeros because of how those file names are formatted
            assert freq_names[i]!="0"
        self.freq_names=freq_names

    def translate_sim_beam_slice(self,CST_filename:str,i:int=0):
        df = pd.read_table(CST_filename, skiprows=[0, 1], sep="\s+", engine="python", 
                           
                           # lots of fields in each CST sim, but only the first three are helpful for forming Stokes I E-field beams (precursor for the Stokes I power beams I form from two pols of a given simulation setup and frequency)
                           names=["theta", "phi",  # spherical coordinates, only valid locally, that specify which direction each beam value describes
                                  "AbsE",          # amplitude of E-field beam for the pol you are currently reading
                                                   # two terms in breaking AbsE into Ludwig-III, which is more nonlocally generalizable than the native CST sph coords
                                  "AbsCr", "PhCr", # 1. if you excite a current in x and your feed is x-polarized, what is the response in y?       
                                  "AbsCo", "PhCo", # 2. if you excite a current in x and your feed is x-polarized, what is the response in x?
                                  "AxRat"])        # polarization ellipticity
        theta_deg=df.theta.values*u.deg
        idx_with_theta_to_keep=np.nonzero(np.abs(theta_deg)<=90.*u.deg)
        linear_units_one_pol=10**(df.AbsE.values/10)[idx_with_theta_to_keep] # non-log values
        theta=theta_deg[idx_with_theta_to_keep].to(u.rad)
        phi_deg=df.phi.values*u.deg
        phi=phi_deg[idx_with_theta_to_keep].to(u.rad)
        x=self.xis[i]*np.sin(theta)*np.cos(phi)
        y=self.xis[i]*np.sin(theta)*np.sin(phi)
        sky_xy_points=np.array([x,y]).T
        return sky_xy_points,linear_units_one_pol
    
    def construct_CST_box(self):
        slice_grid_points=np.array([self.xx_grid,self.yy_grid]).T
        box=np.zeros((self.Nxy,self.Nxy,self.Nfreqs)) # hold interpolated beam slices
        for i in tqdm(range (self.Nfreqs)):
            if self.multi_CST:
                name1=self.beam_sim_directory+self.f_head+self.f_mid1+self.freq_names[i]+self.f_tail
                name2=self.beam_sim_directory+self.f_head+self.f_mid2+self.freq_names[i]+self.f_tail
            else:
                name1=self.beam_sim_directory+self.f_head+self.freq_names[i]+self.f_mid1+self.f_tail
                name2=self.beam_sim_directory+self.f_head+self.freq_names[i]+self.f_mid2+self.f_tail
            sky_xy_points,uninterp_slice_pol1=self.translate_sim_beam_slice(name1, i=i) # both polarizations will be sampled at the same (theta,phi) because they come from the same simulation = same discretization
            _,            uninterp_slice_pol2=self.translate_sim_beam_slice(name2, i=i)            

            product=uninterp_slice_pol1*uninterp_slice_pol2
            product_interpolated=gd(sky_xy_points,product,slice_grid_points,  # assumes pol1, pol2 discretized the same way... they will be, for sensibly-configured simulations
                                    method="nearest") # linear applies nans when extrap would be necessary
            power=product_interpolated/np.max(product_interpolated)
            box[:,:,i]=power

        np.save("CST_box_"+self.box_outname,box)
        self.box=box # centre-origin

class CHORD_sense(object): # modified from a notebook helpfully shared by Debanjan Sarkar in April 2025
    def __init__(
        self,
        spacing:np.ndarray=[b_EW,b_NS], # N-S and E-W baselines (m)
        n_side:np.ndarray=[22,24],    # number of dishes per side of the array (N-S, E-W) directions
        orientation=None,             # same comment about CHORD alignment as in the simulate_array documentation (expects rad!)
        center:np.ndarray=[0,0],      # where to put the axis origin of the antenna location x-y coordinates (if you leave the default in place, it'll make the zero point the physical centre of the array)
        
        freq_cen:float = 900.*u.MHz,                  # central frequency of the observation/survey
        dish_diameter:float = 6.*u.m,                 # dish diameter
        Trcv:float = 30.*u.K,                         # receiver temperature. default = optimistic CHORD prognosis
        latitude:float = DRAO_lat,                    # latitude of the observatory (default = DRAO)
        integration_time:float= 10.*u.s,              # duration of a single integration
        time_per_day:float = 6.*u.hour,               # time spent observing per day
        n_days:int = 100 ,                            # number of days in the observation
        bandwidth:float=80.*u.MHz,                    # bandwidth of the survey/observation
        coherent:bool = False,                        # add baselines coherently if they are not instantaneously redundant?
        tsky_ref_freq:float = 400.*u.MHz,             # frequency to which the sky temp is referenced
        tsky_amplitude:float = 25.*u.K,               # sky temp
        channel_width=CHORD_channel_width_MHz,
        
        horizon_buffer:float = 0.1*littleh/u.Mpc, # how many near-the-horizon modes to exclude
        foreground_model:str = "optimistic",      # foreground model for sensitivity calculations

        sv:bool=False, # extract sample variance from 21cmSense? (defaults to false because 21cmSense is ill-suited to performing these calculations for post-EoR experiments with wide fields of view [like CHORD] and I get this info for free for my CHORD forecasts from my Monte Carlo ensembles)
        tn:bool=True   # thermal noise (this is the other big contributor to the noise calculation, and my main motivation for using 21cmSense at all for CHORD forecasts)
    ):
        bl_max=bl_max.to(u.m)
        bl_min=bl_min.to(u.m)
        dish_diameter=dish_diameter.to(u.m)
        freq_cen=freq_cen.to(u.MHz)
        bandwidth=bandwidth.to(u.MHz)
        integration_time=integration_time.to(u.s)
        tsky_ref_freq=tsky_ref_freq.to(u.MHz)
        tsky_amplitude=tsky_amplitude.to(u.K)
        horizon_buffer=horizon_buffer.to(littleh/u.Mpc)
        bl_max=np.sqrt((spacing[0]*n_side[0])**2+(spacing[1]*n_side[1])**2)
        bl_min=np.min(spacing)
        self.spacing = spacing
        self.n_side = n_side
        self.orientation = orientation
        self.center = center
        self.freq_cen = freq_cen
        self.dish_diameter = dish_diameter
        self.Trcv =  Trcv
        self.latitude = latitude
        self.integration_time = integration_time
        self.time_per_day = time_per_day
        self.n_days = n_days
        n_channels = bandwidth.value/channel_width
        self.n_channels = n_channels
        self.bandwidth = bandwidth
        self.coherent = coherent
        self.bl_max = bl_max
        self.bl_min = bl_min
        self.tsky_ref_freq = tsky_ref_freq
        self.tsky_amplitude = tsky_amplitude
        self. horizon_buffer =  horizon_buffer
        self.foreground_model = foreground_model 
        self.sv=sv
        self.tn=tn

        ant_pos = self.rectangle_generator()
        
        observatory = Observatory(antpos=ant_pos,
                          beam = GaussianBeam(frequency=self.freq_cen,
                                              dish_diameter=self.dish_diameter),
                          Trcv = self.Trcv,   # The receiver temp will dominate over sky temp at this freq. (unlike EoR)
                          latitude = self.latitude)
        
        observation = Observation(observatory = observatory,
                          integration_time = self.integration_time, # The time in sec, telescope integrates to give one sanpshot
                          time_per_day = self.time_per_day,  # The time in hours, to observe per day (a typical choice of 8 hrs)
                          #hours_per_day = self.time_per_day,  # The time in hours, to observe per day (a typical choice of 8 hrs)
                          n_days = self.n_days,    # Total number of days of observation
                          n_channels = self.n_channels, # The number of channels
                          bandwidth = self.bandwidth,  # Bandwidth of obs
                          coherent = self.coherent, # Whether to add different baselines coherently if they are not instantaneously redundant.
                          tsky_ref_freq = self.tsky_ref_freq,
                          tsky_amplitude = self.tsky_amplitude
                          )

        sensitivity = PowerSpectrum(
            observation = observation,
            horizon_buffer = self. horizon_buffer,
            foreground_model = self.foreground_model)
        self.sensitivity=sensitivity
        
    def rectangle_generator(self): # Generate a grid of baseline locations filling a rectangular array for CHORD/HIRAX. 
        if self.spacing is not None:
            if not isinstance(self.spacing, (int, float, list, np.ndarray)):
                raise TypeError('spacing must be a scalar or list/numpy array')
            self.spacing = np.asarray(self.spacing)
            if self.spacing.size < 2:
                self.spacing = np.resize(self.spacing,(1,2))
            if np.all(np.less_equal(self.spacing,np.zeros((1,2)))):
                raise ValueError('spacing must be positive')

        if self.orientation is not None:
            if not isinstance(self.orientation, (int,float)):
                raise TypeError('orientation must be a scalar')

        if self.center is not None:
            if not isinstance(self.center, (list, np.ndarray)):
                raise TypeError('center must be a list or numpy array')
            self.center = np.asarray(self.center)
            if self.center.size != 2:
                raise ValueError('center should be a 2-element vector')
            self.center = self.center.reshape(1,-1)

        if self.n_side is None:
            raise NameError('Atleast one value of n_side must be provided')
        else:
            if not isinstance(self.n_side,  (int, float, list, np.ndarray)):
                raise TypeError('n_side must be a scalar or list/numpy array')
            self.n_side = np.asarray(self.n_side)
            if self.n_side.size < 2:
                self.n_side = np.resize(self.n_side,(1,2))
            if np.all(np.less_equal(self.n_side,np.zeros((1,2)))):
                raise ValueError('n_side must be positive')

            n_total = np.prod(self.n_side, dtype=np.uint8)
            xn,yn = self.n_side
            xs,ys=self.spacing
            n_total = xn*yn

            x = np.arange(0, xn)
            x = x - np.mean(x)
            x = x*xs

            y = np.arange(0, yn)
            y = y - np.mean(y)
            y = y*ys 
        
            z = np.zeros(n_total)
            xv, yv = np.meshgrid(x,y, indexing="ij")
            xy = np.hstack((xv.reshape(-1,1),yv.reshape(-1,1)))

        if len(xy) != n_total:
            raise ValueError('Sizes of x- and y-locations do not agree with n_total')

        try:
            self.orientation.to(u.rad)
        except:
            self.orientation=self.orientation*u.rad
        if self.orientation is not None:   # Perform any rotation
            rot_matrix = np.asarray([[np.cos(self.orientation),-np.sin(self.orientation)], 
                                     [np.sin(self.orientation), np.cos(self.orientation)]])
            xy = np.dot(xy, rot_matrix.T)

        if self.center is not None:   # Shift the center
            xy += self.center
     
        z = np.zeros(shape=(n_total,1))
        XY = np.hstack((xy,z))

        return (np.asarray(XY)*u.m)
    
    def sense_1d(self):
        sense1d = self.sensitivity.calculate_sensitivity_1d(thermal=self.tn, sample=self.sv) #default: only thermal
        self.sense1d_k=self.sensitivity.k1d
        self.sense1d_P=sense1d

    def sense_2d(self):
        sense2d = self.sensitivity.calculate_sensitivity_2d(thermal=self.tn, sample=self.sv) # power_thermal = sensitivity.calculate_sensitivity_1d(thermal=tn, sample=sv)#only thermal
        self.sensitivity.plot_sense_2d(sense2d,plttitle="2d sense case: CHORD-like layout, default cyl k-bins",savename="CHORD_sens_default_k.png")
        kperp_keys=sorted(sense2d.keys())
        self.sense2d_kperp=np.array([k.value for k in kperp_keys]) # keys = sorted(sense2d.keys()); x = np.array([v.value for v in keys])
        self.sense2d_kpar= self.sensitivity.observation.kparallel
        self.sense2d_P=sense2d

def memo_ii_plotter(ensemble_of_spectra:np.ndarray,                       # indexed as (N_complexity_cases, N_k_perp, N_k_par)
                    ensemble_ids:np.ndarray,                              # names for each power spectrum quantity ("spectrum" for short, even though this is a misnomer in the case of ratios and residuals) in the ensemble according to the number of fiducial and perturbed beam types (N_complexity_cases,)
                    colourmap,                                            # for imshowing each power spectrum quantity
                    k_perp:np.ndarray, k_par:np.ndarray,                  # k-perp and k-par bins that anchor each plotted spectrum
                    case_title:str, case_units:str,                       # title describing this power spectrum quantity and the corresponding units
                    save_name:str,                                        # name for the summary figure
                    norm_ext=None,                                             # if there is a physically motivated natural middle of the colour bar (e.g. 1 for a ratio or 0 for a residual), pass it to the plotter along with the extent of the range about this midpoint (possibly informed by the extent of the systematics you plugged into the simulation)
                    nu_ctr:float=600*u.MHz,                                         # only necessary if I insist on plotting the wedge 
                    k1_inset:float=0.06/u.Mpc, 
                    k2_inset:float=0.1/u.Mpc,
                    k3_inset:float=0.4/u.Mpc, # 2.5/u.Mpc): # k-scales of interest to sample each spectrum in the ensemble
                    plot_log:bool=False,
                    plot_square_insets=False):
    N_spectra=len(ensemble_of_spectra)
    assert(N_spectra==len(ensemble_ids)), "mismatched number of spectra and spectrum names"
    Na=int(np.ceil(np.sqrt(N_spectra)))
    Nb=int(np.ceil(N_spectra/Na))
    if Na>Nb:
        N_LHS_rows=Nb
        N_LHS_cols=Na
    else:
        N_LHS_rows=Na
        N_LHS_cols=Nb
    k_perp=k_perp.to(1/u.Mpc)
    k_par=k_par.to(1/u.Mpc)
    cyl_extent=[k_perp[0].value,k_perp[-1].value,k_par[0].value,k_par[-1].value]
    np.save("cyl_extent.txt",cyl_extent)
    k_perp_grid,k_par_grid=np.meshgrid(k_perp,k_par, indexing="ij")*k_par.unit
    k_mag_grid=np.sqrt(k_perp_grid**2+k_par_grid**2)
    values_of_k=np.zeros((N_spectra,3))

    fig = plt.figure(figsize=(N_LHS_cols*4, N_LHS_cols*3),layout="constrained")
    gs = gridspec.GridSpec(N_LHS_rows, N_LHS_cols+2, figure=fig)
    axs = [[fig.add_subplot(gs[row, col]) for col in range(N_LHS_cols)] for row in range(N_LHS_rows)] # grid for the left
    ax_right = fig.add_subplot(gs[:, N_LHS_cols:]) # summary holder on the right

    inset_label=""
    if plot_square_insets:
        inset_label="INSETS_"

    print("\n")
    for k in range(N_spectra):
        i=k//N_LHS_cols
        j=k%N_LHS_cols
        spec=ensemble_of_spectra[k,:,:] # remaining indices: N complexity cases, N k-perp, N k-par
        specshape=spec.shape
        spec_to_plot=np.copy(spec)
        if isinstance(spec_to_plot, Quantity):
            spec_to_plot_de_dimensionalized=spec_to_plot.value
            ensemble_of_spectra_de_dimensionalized=ensemble_of_spectra.value
        else:
            spec_to_plot_de_dimensionalized=spec_to_plot
            ensemble_of_spectra_de_dimensionalized=ensemble_of_spectra
        if plot_log:
            print("plot_log branch")
            # if (type(norm_ext)==list):
                # vminlog,vmaxlog=norm_ext
            # else:
            off=2
            vminlog=np.log10(np.nanpercentile(spec_to_plot_de_dimensionalized,off))
            vmaxlog=np.log10(np.nanpercentile(spec_to_plot_de_dimensionalized,100-off))

            if vminlog*vmaxlog>0: # if they have the same sign
                vcentre=np.log10(np.nanmean(spec_to_plot_de_dimensionalized))
            else:
                vcentre=0
            print("vminlog,vcentre,vmaxlog=",vminlog,vcentre,vmaxlog)
            norm=TwoSlopeNorm(vcentre,
                                vmin=vminlog,vmax=vmaxlog)

            if norm_ext is not None:
                mid=np.percentile(ensemble_of_spectra_de_dimensionalized,30)
                ex=np.std(ensemble_of_spectra_de_dimensionalized)
                norm=LogNorm(vmin=mid-ex,vmax=mid+ex)
                print("plot_log -> norm_ext is not None sub-branch")
        else:
            print("not plot_log branch")
            actualmax=np.nanmax(ensemble_of_spectra_de_dimensionalized)
            actualmin=np.nanmin(ensemble_of_spectra_de_dimensionalized)
            large=np.nanmax(np.abs(ensemble_of_spectra_de_dimensionalized))
            half_middle=0.5*large # fallback: put all power spectra in the ensemble on the same colour scales, informed by the extreme range
            if norm_ext is None:
                norm_ext=half_middle # branch for absolute quantities: 
            if (type(norm_ext)==list):
                ne,vmax=norm_ext
                if ne<0:
                    ne=0.01*vmax
                elif ne==0:
                    ne=1e-9
            else:
                ne=norm_ext
                vmax=np.nanmax(ensemble_of_spectra_de_dimensionalized)
            print("norm_ext=",norm_ext)
            if np.nanmin(ensemble_of_spectra_de_dimensionalized)>=0:
                vmin_use=actualmin
                if actualmin<0:
                    vmin_use=1e-6
                norm=LogNorm(vmin=vmin_use,vmax=actualmax)
            else:
                if isinstance(ne, u.Quantity):
                    ne=ne.value
                norm=SymLogNorm(1e-5*large,vmin=-1.5*large,vmax=1.5*large)
        
        im=axs[i][j].imshow(spec_to_plot.T, cmap=colourmap, origin="lower", extent=cyl_extent, norm=norm)
        xlims_to_use=axs[i][j].get_xlim()
        ylims_to_use=axs[i][j].get_ylim()
        axs[i][j].plot(k_perp,wedge_kpar(nu_ctr,k_perp),c="tab:red",label="extent of FG wedge")
        axs[i][j].set_xlim(xlims_to_use)
        axs[i][j].set_ylim(ylims_to_use)
        if plot_square_insets:
            axs[i][j].set_ylim(xlims_to_use) # hacky but works (practically, I'll always have a broader k-parallel range)
        axs[i][j].set_xlabel("k$_\perp$")
        axs[i][j].set_ylabel("k$_{||}$")
        axs[i][j].tick_params(axis='x', labelrotation=30)
        axs[i][j].set_title(ensemble_ids[k])
        axs[i][j].set_aspect("equal")
        # axs[i][j].set_xscale("log")
        # axs[i][j].set_yscale("log")
        if plot_log:
            neg_ticks = np.linspace(vminlog, 0., num=4, endpoint=False)
            pos_ticks = np.linspace(0., vmaxlog, num=4, endpoint=True)
            ticks = [*neg_ticks, 0, *pos_ticks]
            plt.colorbar(im,ax=axs[i][j],shrink=0.6,extend="both", ticks=ticks)
        else: 
            plt.colorbar(im,ax=axs[i][j],shrink=0.6,extend="both")

        idx_for_k1=np.argmin(np.abs(k_mag_grid-k1_inset))
        idx_for_k1=np.unravel_index(idx_for_k1,specshape)
        par_idx_for_k2=np.argmin(np.abs(k_par-k2_inset))
        idx_for_k3=np.argmin(np.abs(k_mag_grid-k3_inset))
        idx_for_k3=np.unravel_index(idx_for_k3,specshape)
        values_of_k[k]=[ spec[idx_for_k1], spec[0,par_idx_for_k2], spec[idx_for_k3] ]
        print("LIM review k=0.1:",spec[0,par_idx_for_k2])

    axs[0][0].legend()
    complexity_indices=np.arange(N_spectra)
    ax_right.scatter(complexity_indices,values_of_k[:,0],label=str(np.round(k1_inset,4))+" (~1st BAO wiggle scale)")
    ax_right.scatter(complexity_indices,values_of_k[:,1],label=str(np.round(k2_inset,4))+" (LIM review comparison scale)")
    ax_right.scatter(complexity_indices,values_of_k[:,2],label=str(np.round(k3_inset,4))+" (~CHIME scale)")
    ax_right.set_xticks(complexity_indices, labels=ensemble_ids, rotation=40)
    ax_right.set_xlabel("N CST types, N pointing errors")
    ax_right.set_ylabel("power spectrum quantity "+case_units)
    ax_right.set_title("insets for k closest to...")
    ax_right.legend(fontsize="small")

    plt.suptitle("ingredients of this power spectrum quantity: "+case_title)
    plt.savefig(inset_label+save_name+".png",dpi=400)
    plt.close()

def save_args_to_file(frame:str, filepath:str="settings.json"):
    args, _, _, values = inspect.getargvalues(frame)
    settings = {arg: values[arg] for arg in args}
    with open(filepath, "w") as f:
        json.dump(settings, f, indent=2, default=str)

def pointing_family(original_pointing,N,seed=270426):
    rng=np.random.default_rng(seed)
    orig_norm=np.linalg.norm(original_pointing)
    unscaled_pointings=[[0.,0.,0.]]
    unscaled_norms=np.asarray(orig_norm)
    if N>0:
        unscaled_pointings_to_append=rng.normal(size=(N,3))
        unscaled_norms_to_append=    np.linalg.norm(unscaled_pointings_to_append,axis=1,keepdims=True)
        unscaled_pointings=np.vstack((unscaled_pointings,unscaled_pointings_to_append))
        unscaled_norms=np.vstack((unscaled_norms,unscaled_norms_to_append))

    rescaled_pointings=unscaled_pointings/unscaled_norms*orig_norm
    return rescaled_pointings

def power_comparison_plots(redo_window_calc:bool=False, redo_box_calc:bool=False,
              array_version:str="pathfinder", nu_ctr:float=800,
              frac_tol_conv=0.1, N_th_k=1024, 
              Npix=256, transverse_half_angle=flat_enough,
              antenna_dist="random", 
              which_power="P",
              evol_thresh=def_evolution_threshold,
                  
              wedge_cut=False, layer_foregrounds=True, pointing_errors=[0.,0.,0.],
              LoS_apo=True,transverse_apo=False,
                  
              freq_bin_width=CHORD_channel_width_MHz,
              N_timesteps=def_N_timesteps, N_hrs=hrs_per_night,

              CST_lo=None,CST_hi=None,CST_deltanu=None,
              beam_sim_directory=None,f_mid1="pol1/f_",f_mid2="pol2/f_",f_tail="_GHz.txt",
              CST_f_head_fidu="farfield_(f=",CST_f_head_syst="farfield_(f=",
              
              from_incomplete_MC=False,
              contaminant_or_window=None, k_idx_for_window=0,
              isolated=False,seed=None,
              plot_square_insets=False):
    save_args_to_file(inspect.currentframe())

    ############################## other survey management factors ########################################################################################################################
    nu_ctr=nu_ctr.to(u.MHz)
    nu_ctr_Hz=nu_ctr.to(u.Hz)
    wl_ctr_m=c/nu_ctr_Hz
    wl_ctr_m=wl_ctr_m.decompose()

    ############################## baselines and beams ########################################################################################################################
    b_NS_CHORD=8.5*u.m
    N_NS_CHORD=24
    b_EW_CHORD=6.3*u.m
    N_EW_CHORD=22
    bminCHORD=np.min([b_NS_CHORD.value,b_EW_CHORD.value])*u.m.decompose() # force astropy to simplify 1/Hz * 1/s

    if (array_version=="pathfinder"): # 10x7=70 antennas (64 w/ gaps for receiver huts and site geometry constraints), 123 baselines
        bmaxCHORD=np.sqrt((b_NS_CHORD*10)**2+(b_EW_CHORD*7)**2) # pathfinder (as per the CHORD-all telecon on May 26th, but without holes)
    elif array_version=="full": # 24x22=528 antennas (512 w/ receiver hut gaps), 1010 baselines
        bmaxCHORD=np.sqrt((b_NS_CHORD*N_NS_CHORD)**2+(b_EW_CHORD*N_EW_CHORD)**2)
    else:
        raise ValueError("unknown array layout (not pathfinder or full)")

    ############################## pipeline administration ########################################################################################################################
    if contaminant_or_window is not None:
        c_or_w="wind"
    else:
        c_or_w="cont"
    per_chan_syst_string="none"
    per_chan_syst_name=""
    antenna_dist_string="rand"
    if antenna_dist=="corner":
        antenna_dist_string="corn"
    elif antenna_dist=="column":
        antenna_dist_string="rwcl"
    elif antenna_dist=="frame":
        antenna_dist_string="frme"
    elif antenna_dist=="hybrid":
        antenna_dist_string="hybr"
    elif antenna_dist!="random":
        raise ValueError("unknown antenna_dist")

    print("power_comparison_plots: CST_f_head_syst =",CST_f_head_syst)
    if type(CST_f_head_syst)==str: # make even the single-CST-type case iterable
        CST_f_head_syst=[CST_f_head_syst]
    # assert (type(CST_f_head_syst)==np.ndarray or type(CST_f_head_syst)==list) and type(CST_f_head_syst[0])==str # this was useful when I didn't have a None placeholder
    N_CST_types=len(CST_f_head_syst)+1
    if (len(pointing_errors)==3 and type(pointing_errors[0])==int):
        pointing_errors=[pointing_errors] # associate one pointing error with one CST case
    if N_CST_types>1: # length-M list of length-N_m lists of length-3 lists
        N_max_pointing_errors_each_CST=[len(pter_per_CST) for pter_per_CST in pointing_errors]
    else: # pointing_errors is a list of three-element lists
        N_max_pointing_errors_each_CST=[len(pointing_errors)]
    N_pointing_errors_each_CST=[np.arange(0,N_max_pt_er+1,dtype=np.int8) for N_max_pt_er in N_max_pointing_errors_each_CST]
    complexity_cases=[]
    complexity_ids=[]
    for a in range(1,N_CST_types+1):
        for b in range(N_max_pointing_errors_each_CST[a-1]):
            point=N_pointing_errors_each_CST[a-1][b]
            complexity_cases.append([a,point])
            complexity_ids.append("[{},{}]".format(a,point)) # previous version rendered locally as [a,'b']

    power_quantities_all=[]
    Delta2_quantities_all=[]
    for i,complexity_type in enumerate(complexity_cases):
        print("\n\n\nabout to handle complexity case",complexity_type)
        t00=time.time()
        if N_CST_types==0:
            N_fidu_types_i,N_pert_types_i=complexity_type
            complexity_part="Nreal_"+str(N_fidu_types_i)+"__"\
                            "Npert_"+str(N_pert_types_i)+"__"
            related_to_N_of_types={"N_fidu_types":N_fidu_types_i,"N_pert_types":N_pert_types_i}
        else:
            NCST_i,Npoint_i=complexity_type
            related_to_N_of_types={} # this info comes from unpacking in this mode now
            complexity_id_i=str(complexity_type)
            complexity_part="N_CST_types_"+str(NCST_i)+"__"+"N_ptg_err_"+str(Npoint_i)
            if Npoint_i>0:
                pointing_errors_i=pointing_errors_i=pointing_errors[NCST_i-1][:Npoint_i+1]
            else:
                pointing_errors_i=[[0.,0.,0.,]]

            if i<len(complexity_cases):
                CST_f_head_syst_i=CST_f_head_syst[:NCST_i]
            else:
                CST_f_head_syst_i=CST_f_head_syst
        
        ioname=array_version+"_"+c_or_w+"_"+"_"\
           ""+per_chan_syst_string+"_"+per_chan_syst_name+"_"\
           ""+str(int(nu_ctr.value))+"MHz__"+complexity_part+"_"\
           "dist_"+antenna_dist_string+"__"\
           "layer_"+str(layer_foregrounds)+"__"\
           "wedge_"+str(wedge_cut)+"__"\
           "seed_"+str(seed)
        
        if (complexity_type!=4 and antenna_dist=="corner"):
            continue

        # PIPELINE ADMIN FOR THIS PA SYSTEMATIC PERMUTATION
        antdist=antenna_dist
        if Npoint_i==0 and NCST_i==1:
            CST_f_head_syst_i="" # literally just use fiducial for both num and denom everywhere
        observation=beam_effects(# SCIENCE
                                    # the observation
                                    bminCHORD,bmaxCHORD,                                                       
                                    nu_ctr,freq_bin_width,                                                 
                                    evolution_threshold=evol_thresh,   
                                    Npix=Npix, transverse_half_angle=transverse_half_angle,    
                                    
                                    # numerical beam perturbation parameters
                                    antenna_distribution=antdist,array_version=array_version,
                                    **related_to_N_of_types,
                                    CST_lo=CST_lo,CST_hi=CST_hi,CST_deltanu=CST_deltanu,ioname=ioname,
                                    beam_sim_directory=beam_sim_directory,f_mid1=f_mid1,f_mid2=f_mid2,f_tail=f_tail,
                                    CST_f_head_fidu=CST_f_head_fidu,CST_f_head_syst=CST_f_head_syst_i,
                                    pointing_errors=pointing_errors_i,

                                    # FORECASTING
                                    P_fid_for_cont_pwr=contaminant_or_window, k_idx_for_window=k_idx_for_window,
                                    wedge_cut=wedge_cut, layer_foregrounds=layer_foregrounds,

                                    # NUMERICAL 
                                    N_theory_k=N_th_k,                                        
                                    init_and_box_tol=0.05,CAMB_tol=0.05,                                 
                                    frac_tol_conv=frac_tol_conv,seed=seed,                                         
                                    ftol_deriv=1e-16,maxiter=5,   
                                    LoS_apo=LoS_apo,transverse_apo=transverse_apo,
                                    N_timesteps=N_timesteps, N_hrs=N_hrs,

                                    # CONVENIENCE
                                    heavy_beam_recalc=redo_box_calc                                    
                                    )
        
        recalc_co_fi_xx_fg=False
        recalc_co_fi_sy_fg=False
        recalc_xx_fi_sy_fg=False
        recalc_xx_fi_xx_fg=False
        recalc_co_fi_xx_xx=False
        recalc_co_fi_sy_xx=False
        recalc_co_xx_xx_fg=False
        if isolated==False:
            recalc_co_fi_xx_fg=True
            recalc_co_fi_sy_fg=True
            recalc_xx_fi_sy_fg=True
            recalc_xx_fi_xx_fg=True
            recalc_co_fi_xx_xx=True
            recalc_co_fi_sy_xx=True
            recalc_co_xx_xx_fg=True
        
        elif isolated=="co_fi_xx_fg":
            recalc_co_fi_xx_fg=True
        elif isolated=="co_fi_sy_fg":
            recalc_co_fi_sy_fg=True
        elif isolated=="xx_fi_sy_fg":
            recalc_xx_fi_sy_fg=True
        elif isolated=="xx_fi_xx_fg":
            recalc_xx_fi_xx_fg=True
        elif isolated=="co_fi_xx_xx":
            recalc_co_fi_xx_xx=True
        elif isolated=="co_fi_sy_xx":
            recalc_co_fi_sy_xx=True
        elif isolated=="co_xx_xx_fg":
            recalc_co_xx_xx_fg=True

        print("about to perform or load Monte Carlos")
        P_unit=u.mK**2 *observation.comoving_mid.unit**3
        if not from_incomplete_MC:
            if redo_window_calc:
                t0=time.time()
                observation.calc_power_contamination(isolated=isolated) # loops over complexity
                P_co_xx_xx_xx=observation.P_co_xx_xx_xx
                np.save("P_co_xx_xx_xx_"+ioname+".npy",P_co_xx_xx_xx.value)
                P_xx_xx_xx_fg=observation.P_xx_xx_xx_fg
                np.save("P_xx_xx_xx_fg_"+ioname+".npy",P_xx_xx_xx_fg.value)
                t1=time.time()
                print("Pcont calculation time was",t1-t0)

                if recalc_co_fi_xx_fg:
                    P_co_fi_xx_fg=observation.P_co_fi_xx_fg
                    np.save("P_co_fi_xx_fg_"+ioname+".npy",P_co_fi_xx_fg.value)
                if recalc_co_fi_sy_fg:
                    P_co_fi_sy_fg=observation.P_co_fi_sy_fg
                    np.save("P_co_fi_sy_fg_"+ioname+".npy",P_co_fi_sy_fg.value)
                if recalc_xx_fi_sy_fg:
                    P_xx_fi_sy_fg=observation.P_xx_fi_sy_fg
                    np.save("P_xx_fi_sy_fg_"+ioname+".npy",P_xx_fi_sy_fg.value)
                if recalc_xx_fi_xx_fg:
                    P_xx_fi_xx_fg=observation.P_xx_fi_xx_fg
                    np.save("P_xx_fi_xx_fg_"+ioname+".npy",P_xx_fi_xx_fg.value)
                if recalc_co_fi_xx_xx:
                    P_co_fi_xx_xx=observation.P_co_fi_xx_xx
                    np.save("P_co_fi_xx_xx_"+ioname+".npy",P_co_fi_xx_xx.value)
                if recalc_co_fi_sy_xx:
                    P_co_fi_sy_xx=observation.P_co_fi_sy_xx
                    np.save("P_co_fi_sy_xx_"+ioname+".npy",P_co_fi_sy_xx.value)
                if recalc_co_xx_xx_fg:
                    P_co_xx_xx_fg=observation.P_co_xx_xx_fg
                    np.save("P_co_xx_xx_fg_"+ioname+".npy",P_co_xx_xx_fg.value)

                P_CO_XX_XX_XX=observation.P_CO_XX_XX_XX
                np.save("P_CO_XX_XX_XX__"+ioname+".npy",P_CO_XX_XX_XX.value)

                N_per_realization=observation.N_per_realization
                np.save("N_per_realization_"+ioname+".npy",N_per_realization)
                kperp_internal=observation.kperpbins_internal[:-1]
                kpar_internal=observation.kparbins_internal[:-1]
                np.save("kpar_internal_"+ioname+".npy",kpar_internal.value)
                np.save("kperp_internal_"+ioname+".npy",kperp_internal.value)
                if isolated is not False: # break early if you just calculate one windowed power spectrum at a time
                    return None

            else:
                P_co_fi_xx_fg=np.load("P_co_fi_xx_fg_"+ioname+".npy")*P_unit
                P_co_fi_sy_fg=np.load("P_co_fi_sy_fg_"+ioname+".npy")*P_unit
                P_xx_fi_sy_fg=np.load("P_xx_fi_sy_fg_"+ioname+".npy")*P_unit
                P_xx_fi_xx_fg=np.load("P_xx_fi_xx_fg_"+ioname+".npy")*P_unit
                P_co_fi_xx_xx=np.load("P_co_fi_xx_xx_"+ioname+".npy")*P_unit
                P_co_fi_sy_xx=np.load("P_co_fi_sy_xx_"+ioname+".npy")*P_unit
                P_co_xx_xx_fg=np.load("P_co_xx_xx_fg_"+ioname+".npy")*P_unit

                P_co_xx_xx_xx=np.load("P_co_xx_xx_xx_"+ioname+".npy")*P_unit
                P_xx_xx_xx_fg=np.load("P_xx_xx_xx_fg_"+ioname+".npy")*P_unit
                P_CO_XX_XX_XX=np.load("P_CO_XX_XX_XX__"+ioname+".npy")*P_unit
                
                N_per_realization=np.load("N_per_realization_"+ioname+".npy")
                kpar_internal=np.load("kpar_internal_"+ioname+".npy")/u.Mpc # units also by construction
                kperp_internal=np.load("kperp_internal_"+ioname+".npy")/u.Mpc
        else:
            P_co_fi_xx_fg=np.load("P_co_fi_xx_fg_MC_incomplete.npy")*P_unit
            P_co_fi_sy_fg=np.load("P_co_fi_sy_fg_MC_incomplete.npy")*P_unit
            P_xx_fi_sy_fg=np.load("P_xx_fi_sy_fg_MC_incomplete.npy")*P_unit
            P_xx_fi_xx_fg=np.load("P_xx_fi_xx_fg_MC_incomplete.npy")*P_unit
            P_co_fi_xx_xx=np.load("P_co_fi_xx_xx_MC_incomplete.npy")*P_unit
            P_co_fi_sy_xx=np.load("P_co_fi_sy_xx_MC_incomplete.npy")*P_unit
            P_co_xx_xx_fg=np.load("P_co_xx_xx_fg_MC_incomplete.npy")*P_unit

            P_co_xx_xx_xx=np.load("P_co_xx_xx_xx_MC_incomplete.npy")*P_unit
            P_xx_xx_xx_fg=np.load("P_xx_xx_xx_fg_MC_incomplete.npy")*P_unit
            P_CO_XX_XX_XX=np.load("P_CO_XX_XX_XX__MC_incomplete.npy")*P_unit
            
            N_per_realization=np.load("N_per_realization_MC_incomplete.npy")
            kpar_internal=np.load("kpar_internal_"+ioname+".npy")/u.Mpc # units by construction if importing from same pipeline generation
            kperp_internal=np.load("kperp_internal_"+ioname+".npy")/u.Mpc

        Presidual=   P_co_fi_sy_fg-P_co_fi_xx_fg
        Pratio=      P_xx_fi_sy_fg/P_co_xx_xx_xx
        Pisoratio=   P_xx_fi_xx_fg/P_co_xx_xx_xx
        np.save("P_wedge_ratio.npy",Pisoratio.value)
        # Pwedgeratio= P_co_fi_xx_fg/P_co_xx_xx_fg
        Pwedgeratio= P_xx_fi_xx_fg/P_xx_xx_xx_fg
        assert(Pratio.unit.physical_type=="dimensionless" and Pisoratio.unit.physical_type=="dimensionless")
        co_xx_xx_fg_lin=( P_co_xx_xx_fg - P_co_xx_xx_xx - P_xx_xx_xx_fg ).value /P_co_xx_xx_fg.value
        co_fi_xx_fg_lin=( P_co_fi_xx_fg - P_co_fi_xx_xx - P_xx_fi_xx_fg ).value /P_co_fi_xx_fg.value
        co_fi_sy_fg_lin=( P_co_fi_sy_fg - P_co_fi_sy_xx - P_xx_fi_sy_fg ).value /P_co_fi_sy_fg.value
        co__divby__fg=P_co_xx_xx_xx/P_xx_xx_xx_fg

        k_perp_grid,k_par_grid=np.meshgrid(kperp_internal,kpar_internal, indexing="ij")
        k_mag_grid=np.sqrt(k_perp_grid**2+k_par_grid**2)

        power_quantities_this_complexity=np.array([P_xx_fi_sy_fg.value,  P_co_fi_xx_fg.value, P_co_fi_sy_fg.value, Presidual.value,     Pratio,        
                                                   P_xx_xx_xx_fg.value,  Pisoratio,           P_co_xx_xx_xx.value, P_co_fi_xx_xx.value, P_co_fi_sy_xx.value, 
                                                   P_co_xx_xx_fg.value,                                              P_xx_fi_xx_fg.value, P_CO_XX_XX_XX.value,
                                                   co_xx_xx_fg_lin,      co_fi_xx_fg_lin,     co_fi_sy_fg_lin,     co__divby__fg  ,
                                                   P_co_fi_sy_fg/P_co_fi_xx_fg-1, P_co_fi_sy_xx-P_co_fi_xx_xx, Pwedgeratio.value]) # N_pspec_types x Nkperp x Nkpar
        power_quantities_all.append(power_quantities_this_complexity) # N_complexity_cases x N_pspec_types x Nkperp x Nkpar
        
        Delta2_quantities_this_complexity=[P_qty*k_mag_grid**3/(2*pi**2) for P_qty in power_quantities_this_complexity]
        Delta2_quantities_all.append(Delta2_quantities_this_complexity)
        t01=time.time()
        print("handled complexity case",complexity_id_i,"in",t01-t00,"s")

    power_quantities_all=np.asarray(power_quantities_all)
    Delta2_quantities_all=np.asarray(Delta2_quantities_all)
    N_plots=power_quantities_this_complexity.shape[0]
    abs_map=cmasher.voltage # also consider rainforest, fall, ...others
    rel_map=cmasher.prinsenvlag

    if which_power=="P":
        absolute_units="(mK$^2$ Mpc$^3$)"
    elif which_power=="Delta2":
        absolute_units="(mK$^2$)"
    relative_units="(unitless)"

    ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   
    abs_co_no_fg_indices=np.r_[7,8,9,12]
    abs_co_fg_indices=np.r_[1,2,10]
    abs_co_beam_indices=np.r_[8,9]
    abs_co_indices=np.r_[7,12]
    cosmoratio_indices=np.r_[4,6]

    abs_residual=[np.percentile(Presidual.value,90),
                    np.nanmax(np.abs(Presidual.value))]
    coxxxxfg_lin=[np.percentile(co_xx_xx_fg_lin,90),
                    np.nanmax(np.abs(co_xx_xx_fg_lin)) if not np.all(np.isnan(co_xx_xx_fg_lin)) else 1]
    cofixxfg_lin=[np.percentile(co_fi_xx_fg_lin,90),
                    np.nanmax(np.abs(co_fi_xx_fg_lin)) if not np.all(np.isnan(co_fi_xx_fg_lin)) else 1]
    cofisyfg_lin=[np.percentile(co_fi_sy_fg_lin,90),
                    np.nanmax(np.abs(co_fi_sy_fg_lin)) if not np.all(np.isnan(co_fi_sy_fg_lin)) else 1]
    co_d_fg=[np.nanmax(co__divby__fg.value)-np.nanmin(co__divby__fg.value),
             np.nanmax(co__divby__fg.value)] #   if (type(norm_ext)==list): ne,vmax=norm_ext
    norm_ext_for_wedge_contrast=[np.percentile(Pisoratio,90), np.max(np.abs(Pisoratio))]
    if which_power=="Delta2":
        abs_residual=[np.percentile(Delta2_quantities_all[:,3,:,:],90),
                      np.nanmax(np.abs(Delta2_quantities_all[:,3,:,:]))]
        coxxxxfg_lin=[np.percentile(Delta2_quantities_all[:,-6,:,:],90),
                      np.nanmax(np.abs(Delta2_quantities_all[:,-6,:,:]))]
        cofixxfg_lin=[np.percentile(Delta2_quantities_all[:,-5,:,:],90),
                      np.nanmax(np.abs(Delta2_quantities_all[:,-5,:,:]))]
        cofisyfg_lin=[np.percentile(Delta2_quantities_all[:,-4,:,:],90),
                      np.nanmax(np.abs(Delta2_quantities_all[:,-4,:,:]))]
        co_d_fg=[1e-3*np.percentile(Delta2_quantities_all[:,-3,:,:].value,98),
                 np.nanmax(np.abs(Delta2_quantities_all[:,-3,:,:].value))]
        norm_ext_for_wedge_contrast=[np.percentile(Delta2_quantities_all[:,6,:,:].value,90),
                                     np.max(np.abs(Delta2_quantities_all[:,6,:,:].value))]

    co_fi_sy_fg_str="cosmo + fidu beam + syst + fg"
    co_fi_xx_fg_str="cosmo + fidu beam + fg"

    # vers_name, units, save_name, norm_ext, cmap, plotlog
    xx_fi_sy_fg_params=                       ["fidu beam + syst + fg", # ["log10[ fidu beam + syst + fg ]",
                                                absolute_units, 
                                               "fidu_syst_fg",
                                                None,
                                                abs_map]
    
    co_fi_xx_fg_params=                       [ co_fi_xx_fg_str,
                                                absolute_units,
                                               "cosmo_fidu_fg",
                                                None,
                                                abs_map]
    
    co_fi_sy_fg_params=                       [ co_fi_sy_fg_str,
                                                absolute_units,
                                               "cosmo_fidu_syst_fg",
                                                None,
                                                abs_map]
    
    Presidual_params=                         ["("+co_fi_sy_fg_str+") - ("+co_fi_xx_fg_str+")",
                                                absolute_units,
                                               "cosmo_fidu_syst_fg__minus__cosmo_fidu_fg",
                                                abs_residual,
                                                rel_map]
    
    Pratio_params=                            ["(fidu beam + syst + fg) / cosmo", #["log10[ (fidu beam + syst + fg) / cosmo ]", 
                                                relative_units,
                                               "fidu_syst_fg__divby__cosmo",
                                                None,
                                                rel_map]
    
    xx_xx_xx_fg_params=                       ["fg", #["log10[ fg ]",                                
                                                absolute_units,
                                               "fg",
                                                None,
                                                abs_map]
    
    isoratio_params=                          ["(fidu beam + fg) / cosmo", #["log10[ (fidu beam + fg) / cosmo ]",
                                                relative_units,
                                               "fidu_fg__divby__cosmo",
                                                norm_ext_for_wedge_contrast,
                                                rel_map]
    
    co_xx_xx_xx_params=                       ["cosmo",
                                                absolute_units,
                                               "cosmo",
                                                None,
                                                abs_map]
    
    co_fi_xx_xx_params=                       ["cosmo + fidu beam",
                                                absolute_units,
                                               "cosmo_fidu",
                                                None,
                                                abs_map]
    
    co_fi_sy_xx_params=                       ["cosmo + fidu beam + syst",
                                                absolute_units,
                                               "cosmo_fidu_syst",
                                                None,
                                                abs_map]
    
    co_xx_xx_fg_params=                       ["cosmo + fg",
                                                absolute_units,
                                               "cosmo_fg",
                                                None,
                                                abs_map]
    
    xx_fi_xx_fg_params=                       ["fidu beam + fg", #["log10[ fidu beam + fg ]",
                                                absolute_units,
                                               "fidu_fg",
                                                None,
                                                abs_map]
    
    P_CO_XX_XX_XX_params=                     ["COSMO",
                                                absolute_units,
                                               "COSMOCOSMO",
                                                # abs_co_no_fg,
                                                None,
                                                abs_map]
    
    co_xx_xx_fg_lin_params=                   ["cosmo–fg linearity frac dif",
                                                relative_units,
                                               "cosmo_fg_linearity",
                                                coxxxxfg_lin,
                                                rel_map]
    
    co_fi_xx_fg_lin_params=                   ["cosmo–fidu beam–fg linearity frac dif",
                                                relative_units,
                                               "cosmo_fidu_fg_linearity",
                                                cofixxfg_lin,
                                                rel_map]
    
    co_fi_sy_fg_lin_params=                   ["all linearity frac dif",
                                                relative_units, 
                                               "all_linearity",
                                                cofisyfg_lin,
                                                rel_map]
    
    co__divby__fg_params=                     ["cosmo / fg", #["log10[ cosmo / fg ]",
                                                relative_units,
                                               "cosmo__divby__fg",
                                                co_d_fg,
                                                rel_map]
    
    co_fi_sy_fg__divby__P_co_fi_xx_fg_params= ["( "+co_fi_sy_fg_str+") / ("+co_fi_xx_fg_str+" ) - 1",
                                                relative_units,
                                               "cosmo_fidu_syst_fg__divby__cosmo_fidu_fg",
                                                None,
                                                rel_map]
    
    co_fi_sy_xx__minus__co_fi_xx_xx_params=   ["( cosmo + fidu beam + syst ) - ( cosmo + fidu beam )",
                                                relative_units,
                                               "cosmo_fidu_syst__minus__cosmo_fidu",
                                                None,
                                                rel_map]

    Pwedgeratio_params= ["P WEDGE RATIO",
                         relative_units,
                         "P_WEDGE_RATIO",
                         None,
                         rel_map]

    ensemble_of_plot_params=[xx_fi_sy_fg_params,                     co_fi_xx_fg_params,     co_fi_sy_fg_params,                       
                             Presidual_params,                       Pratio_params,          xx_xx_xx_fg_params,     
                             isoratio_params,                        co_xx_xx_xx_params,     co_fi_xx_xx_params,   co_fi_sy_xx_params, 
                             co_xx_xx_fg_params,                     xx_fi_xx_fg_params,     P_CO_XX_XX_XX_params, co_xx_xx_fg_lin_params, 
                             co_fi_xx_fg_lin_params,                 co_fi_sy_fg_lin_params, co__divby__fg_params, co_fi_sy_fg__divby__P_co_fi_xx_fg_params, 
                             co_fi_sy_xx__minus__co_fi_xx_xx_params, Pwedgeratio_params]
    ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   ###    ###   

    print("\n\n")
    if which_power=="P":
        power_quantities_all_correct_type=power_quantities_all
    elif which_power=="Delta2":
        power_quantities_all_correct_type=Delta2_quantities_all
    for i in range(N_plots): # iterate over plot cases
        power_quantity_this_plot_case=power_quantities_all_correct_type[:,i,:,:] # [:,i,:,:] = all complexity cases, ith power spectrum quantity, all kperps, all kpars
        plot_params_i=ensemble_of_plot_params[i]
        vers_name, units, save_name, norm_ext, cmap = plot_params_i
        memo_ii_plotter(power_quantity_this_plot_case, complexity_ids, cmap,
                        kperp_internal, kpar_internal, 
                        vers_name, units, save_name, norm_ext, nu_ctr,
                        plot_square_insets=plot_square_insets)
        print("plotted ",vers_name)