from forecasting_pipeline import *
from matplotlib.colors import LogNorm
import cmasher
fourpi=4*np.pi

plt.rcParams.update({'font.size': 16})

Nxy=512
Nz=191
Lxy=13265.317*u.Mpc
Lz=319.469187*u.Mpc

Deltaxy=Lxy/Nxy
dec_idx=-1.1
inc_idx=1.8

def dec_law(k,dec_idx=dec_idx):
    vals= k**dec_idx
    return vals/np.mean(vals)
def flat_law(k):
    return np.ones_like(k)
def incr_law(k,inc_idx=1.8):
    vals=k**inc_idx
    return vals/np.mean(vals)

N_in=1024
Nsigma=1
aspect=0.25
k_in=np.linspace(1e-4,2,N_in)/u.Mpc
dec_pwr=k_in.value**dec_idx
dec_pwr_norm=np.mean(dec_pwr)
inc_pwr=k_in.value**inc_idx
inc_pwr_norm=np.mean(inc_pwr)
power_unit=u.mK**2*u.Mpc**3

normed_dec_pwr=dec_pwr/dec_pwr_norm*power_unit
normed_inc_pwr=inc_pwr/inc_pwr_norm*power_unit

P_flat=np.ones(N_in)*power_unit
Norm_flat=CenteredNorm(vcenter=1,halfrange=5e-2) # 1e-2 ok
Norm_dec=LogNorm()
Norm_inc=CenteredNorm(vcenter=inc_pwr_norm,halfrange=inc_pwr_norm)
ioname="full_cont__none__600MHz__N_CST_types_1__N_ptg_err_0_dist_hybr__layer_True__wedge_False__seed_None"
M=np.load("fidu_box_MM_"+ioname+".npy")

P_in_options=[
              [ normed_dec_pwr, "decaying_power_law", Norm_dec,  dec_law  ],
              [ P_flat,         "flat",               Norm_flat, flat_law ],
              [ normed_inc_pwr, "growing_power_law",  Norm_inc,  incr_law  ]

              ]
ft=1 # 1/np.sqrt(2), 0.25, 0.01
recalc=False

for P_case in P_in_options:
    P_in,P_name,e2enorm,law=P_case
    if recalc:
        print("Nxy,Nz=",Nxy,Nz)
        fromTb=cosmo_stats(Lxy,Lz=Lz,
                            P_fid=P_in,k_fid=k_in,
                            Nxy=Nxy,Nz=Nz,
                            frac_tol=ft, nu_ctr=600*u.MHz)
        fromTb.power_Monte_Carlo()
        print("P Tb calc complete")
        P_Tb=fromTb.P_binned_MC_complete.value
        np.save("P_"+P_name+"_Tb.npy",P_Tb)

        # good for when you have linearly spaced bins
        # Delta_kperp=fromTb.Deltakxy
        # Delta_kpar=fromTb.Deltakz
        # kperp_bin_grid=fromTb.kperpbins_grid[:-1,:-1]+0.5*Delta_kperp
        # kpar_bin_grid=fromTb.kparbins_grid[:-1,:-1]+0.5*Delta_kpar

        # good for when you have log-spaced bins
        # kperp_bins_grid=fromTb.kperpbins_cartgrid
        # kpar_bins_grid=fromTb.kparbins_cartgrid
        kperp_bins_grid=fromTb.kperpbins_grid
        kpar_bins_grid=fromTb.kparbins_grid
        kperp_bins=fromTb.kperpbins
        kpar_bins=fromTb.kparbins
        # kperp_offsets=np.log(0.5*np.diff(np.exp(kperp_bins_grid.value),axis=0))*kperp_bins_grid.unit # decaying -> saturated; growing -> ramp
        # kpar_offsets= np.log(0.5*np.diff(np.exp(kpar_bins_grid.value), axis=1))*kpar_bins_grid.unit
        kperp_offsets=0.5*np.log(np.diff(np.exp(kperp_bins_grid.value),axis=0))*kperp_bins_grid.unit
        kpar_offsets= 0.5*np.log(np.diff(np.exp(kpar_bins_grid.value), axis=1))*kpar_bins_grid.unit
        # kperp_offsets=np.log(np.diff(np.exp(0.5*kperp_bins_grid.value),axis=0))*kperp_bins_grid.unit # ...
        # kpar_offsets= np.log(np.diff(np.exp(0.5*kpar_bins_grid.value), axis=1))*kpar_bins_grid.unit
        print("shapes of kperp_bins, kpar_bins, kperp_offsets, kpar_offsets: ",kperp_bins.shape, kpar_bins.shape, kperp_offsets.shape, kpar_offsets.shape)
        kperp_bin_for_Ptrue=kperp_bins_grid[:-1,:-1]+kperp_offsets[:,:-1]
        kpar_bin_for_Ptrue=kpar_bins_grid[:-1,:-1]+kpar_offsets[:-1,:]

        print("kperp_bin_for_Ptrue.shape=",kperp_bin_for_Ptrue.shape)
        kcyl_bins_for_Ptrue=np.sqrt(kperp_bin_for_Ptrue**2+kpar_bin_for_Ptrue**2)
        P_true=law(kcyl_bins_for_Ptrue.value)*power_unit # still an ij-indexed quantity
        np.save("P_true_"+P_name+"_Tb.npy",P_Tb)

        fromTbM=cosmo_stats(Lxy,Lz=Lz,
                            P_fid=P_in,k_fid=k_in,
                            Nxy=Nxy,Nz=Nz,
                            MM=M,
                            frac_tol=ft, nu_ctr=600*u.MHz)
        fromTbM.power_Monte_Carlo()
        print("P Tb M calc complete")
        P_TbM=fromTbM.P_binned_MC_complete.value
        P_denominator_TbM=fromTbM.estimator_denom.value
        np.save("P_"+P_name+"_TbM.npy",P_TbM)
        np.save("P_denominator_"+P_name+"_TbM.npy",P_denominator_TbM)

        fromTbX=cosmo_stats(Lxy,Lz=Lz,
                            P_fid=P_in,k_fid=k_in,
                            Nxy=Nxy,Nz=Nz,
                            LoS_apo=True,
                            frac_tol=ft, nu_ctr=600*u.MHz)
        fromTbX.power_Monte_Carlo()
        print("P Tb X calc complete")
        P_TbX=fromTbX.P_binned_MC_complete.value
        np.save("P_"+P_name+"_TbX.npy",P_TbX)

        fromTbMX=cosmo_stats(Lxy,Lz=Lz,
                                P_fid=P_in,k_fid=k_in,
                                Nxy=Nxy,Nz=Nz,
                                MM=M,
                                LoS_apo=True,
                                frac_tol=ft, nu_ctr=600*u.MHz)
        fromTbMX.power_Monte_Carlo()
        print("P Tb M X calc complete")
        P_TbMX=fromTbMX.P_binned_MC_complete.value
        P_denominator_TbMX=fromTbMX.estimator_denom.value
        np.save("P_"+P_name+"_TbMX.npy",P_TbMX)
        np.save("P_denominator_"+P_name+"_TbMX.npy",P_denominator_TbMX)

        print("completed Monte Carlos")

        kperpbins=fromTb.kperpbins
        kparbins=fromTb.kparbins
        np.savetxt("kperpbins.txt",kperpbins.value)
        np.savetxt("kparbins.txt",kparbins.value)

        k_perp_out=fromTb.kperpbins[:-1]
        k_par_out= fromTb.kparbins[:-1]
        cyl_extent=[k_perp_out[0].value,k_perp_out[-1].value,k_par_out[0].value,k_par_out[-1].value]
        np.savetxt("cyl_extent.txt",cyl_extent)
    else:
        P_true=np.load("P_true_"+P_name+"_Tb.npy")*power_unit
        P_Tb=np.load("P_"+P_name+"_Tb.npy")
        P_TbM=np.load("P_"+P_name+"_TbM.npy")
        P_TbX=np.load("P_"+P_name+"_TbX.npy")
        P_TbMX=np.load("P_"+P_name+"_TbMX.npy")

        P_denominator_TbM=np.load("P_denominator_"+P_name+"_TbM.npy")
        P_denominator_TbMX=np.load("P_denominator_"+P_name+"_TbMX.npy")

        cyl_extent=np.genfromtxt("cyl_extent.txt")

        kperpbins=np.genfromtxt("kperpbins.txt")/u.Mpc
        kparbins=np.genfromtxt("kparbins.txt")/u.Mpc

    print("nan mean, std of P_true: ",np.nanmean(P_true),np.nanstd(P_true))
    print("N nans,infs in P_true: ",np.sum(np.isnan(P_true)),np.sum(np.isinf(P_true)))
    print("N nans, infs in kperpbins,kparbins: ",np.sum(np.isnan(kperpbins)),np.sum(np.isinf(kperpbins)),np.sum(np.isnan(kparbins)),np.sum(np.isinf(kparbins)))
    print("kperpbins.shape,kparbins.shape,P_true.shape: ",kperpbins.shape,kparbins.shape,P_true.shape)
    print("type(P_true) =",type(P_true))
    plt.figure()
    plt.pcolormesh(
               kperpbins.value,kparbins.value,
               P_true.value.T,
               edgecolors="k",
               cmap=cmasher.horizon,
               )
    plt.colorbar()
    plt.title(P_in_options[-1][1])
    plt.savefig("P_true_validation.png")
    plt.close()

    _,axs=plt.subplots(1,5,figsize=(12,6),
                       sharey=True,layout="constrained")
    im=axs[0].pcolormesh(
                     kperpbins.value,kparbins.value,
                     P_true.value.T,
                    norm=e2enorm,
                    cmap=cmasher.horizon,
                    # aspect=aspect
                    )
    plt.colorbar(im,ax=axs[0])
    axs[0].set_title("True power\n ")

    res=P_Tb-P_true.value
    im=axs[1].pcolormesh(kperpbins.value,kparbins.value,
                         (res/P_true.value).T,
                    norm=CenteredNorm(halfrange=Nsigma*np.std(res/P_true.value)),cmap="managua",
                    # aspect=aspect
                    )
    plt.colorbar(im,ax=axs[1])
    axs[1].set_title("From T$_b$")

    res=P_TbM-P_true.value
    im=axs[2].pcolormesh(kperpbins.value,kparbins.value,
                         (res/P_true.value).T,
                     norm=CenteredNorm(halfrange=Nsigma*np.std(res/P_true.value)),cmap="managua",
                    #  aspect=aspect
                     )
    plt.colorbar(im,ax=axs[2])
    axs[2].set_title("                      Fractional residuals\nFrom T$_b$, M")

    res=P_TbX-P_true.value
    im=axs[3].pcolormesh(kperpbins.value,kparbins.value,
                         (res/P_true.value).T,
                    norm=CenteredNorm(halfrange=Nsigma*np.std(res/P_true.value)),cmap="managua",
                    # aspect=aspect
                    )
    plt.colorbar(im,ax=axs[3])
    axs[3].set_title("From T$_b$, X")

    res=P_TbMX-P_true.value
    im=axs[4].pcolormesh(kperpbins.value,kparbins.value,
                         (res/P_true.value).T,
                     norm=CenteredNorm(halfrange=Nsigma*np.std(res/P_true.value)),cmap="managua",
                    #  aspect=aspect
                     )
    plt.colorbar(im,ax=axs[4])
    axs[4].set_title("From T$_b$, M, X")
    
    plt.suptitle(P_name+" power end-to-end comparison")

    for i in range(5):
        axs[i].set_xlabel("k$_{\perp}$ (1/Mpc)")
        axs[i].tick_params("x", rotation=45)
    axs[0].set_ylabel("k$_{||}$ (1/Mpc)")
    plt.savefig("E2E_M_X_"+P_name+"_end_to_end.png",dpi=400)
    plt.close()