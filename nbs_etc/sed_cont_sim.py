import matplotlib.pyplot as plt
import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from sim_load import sim_load


def sed_cont_sim(ds):
    # TODO: Make all the functions dynamic
    dir_fil = '/Users/lamoreau/python/ASpec/Starburst99/'
    ad = ds.all_data()
    
    redsh0 = ds.current_redshift
    print(ds.current_redshift)
    # ds.current_redshift, 10.35, 11.15758, 10.58244

    star_age = ad["star", "stellar_ages"].to("Myr").value
    star_mass = ad["star", "particle_mass"].to("Msun").value

    t0 = star_age
    mass = star_mass

    t_now = ds.current_time.to("Myr").value
    print("Time now is", t_now)
    t_form = t_now - star_age

    plt.figure(figsize=(5, 3.5), dpi=150)
    plt.hist(star_age, bins=50, color='steelblue', edgecolor='k', alpha=0.8)
    plt.xlabel("Stellar age (Myr)")
    plt.ylabel("N particles")
    plt.title("Simulated star particle age distribution")
    plt.tight_layout()
    plt.savefig("star_age_hist_sim.png")

    print("time0 is ", star_age)
    print("mass is ", star_mass)
    sort_idx=star_age.argsort()
    # t0_sorted = star_age[sort_idx]
    mass_sorted = star_mass[sort_idx]
    # 2. Compute the running total of mass
    mass_cumsum = np.cumsum(mass_sorted)

    print("Cumulative mass:", mass_cumsum)
    
    # 3. Create your grid and map the cumulative mass onto it efficiently
    time_array = np.linspace(t_form.min(), t_form.max(), 10000)
    indices = np.searchsorted(t_form, time_array, side='right') - 1
    
    # Handle any edge case where index is -1 (before the first star was born)
    cum_mass = np.where(indices >= 0, mass_cumsum[indices], 0.0)

    # --- Plotting ---
    plt.figure(figsize=(5, 3.5), dpi=150)
    plt.plot(time_array, cum_mass, color='firebrick', label="Cumulative mass")
    plt.xlabel("Time (360.44 - Star Age, Myr)")
    plt.ylabel("Cumulative Mass ($M_{\odot}$)")
    plt.title("Cumulative Stellar Mass Growth")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    # --- end diagnostics ---

    # lookup table params
    n1=1
    n2=2
    NN=150 #time bins
    #NN=400
    dim=1221 #number of wavelength bins
    nrows=dim*NN 
    
    # extracting from the lookup table
    time, wav, y1 = np.loadtxt(dir_fil + 'output/salpeter.spectrum1', unpack=True, usecols=(0,n1,n2),max_rows=nrows, skiprows = 6)

    #transformations on lookup table
    time=time/1e6 # get time into megayears
    imax=len(y1)/dim
    print(imax)

    def Htime(z): #hubble time
            t0=566.0
            return t0*((1+z)/10.)**-1.5

    def Hredshift(t): #hubble redshift
            t0=566.0
            return 10.0*(t/t0)**-(2./3)-1.0
    
    cosmo = FlatLambdaCDM(H0=70 * u.km / u.s / u.Mpc, Tcmb0=2.725 * u.K, Om0=0.3)
    d_L0=cosmo.luminosity_distance(redsh0).value*3.08e24 # cm to Mpc

    # in micron
    wav_obs0=wav*(redsh0+1)*1e-4

    # TODO: break down what this means/why have it
    xf=1.0
    y1_obs0=np.array(xf*10**(y1-np.log10(4.*np.pi)-2*np.log10(d_L0))/(1+redsh0))
    # this should be the same as saying divided by 4piLuminosity distance ^2 times (1+z)^2
    # use the exponential form because we have the log luminosity

    # convert to uJy
    mag=1.0 # was 10
    nu=3e10/(wav*1e-8)
    conv=wav/nu
    y1_obs0=y1_obs0*conv/1e-29*mag*(1+redsh0)**2

    y_tot0=np.zeros(dim-1)
    for ii in range(0,len(t0)-1): #this is taking the desired time stamp and pulling out the correct wavelength
            i=int(t0[ii]/2.0)
            if (i >=0 and i<imax):
                #print(ii,i)
                a1=dim*i
                b1=dim*(i+1)-1
                weight=mass[ii]/1.e6
                y_tot0=y_tot0+weight*y1_obs0[a1:b1]    
                #print(wav_obs[a1],wav_obs[b1])
    
    in_range = (t0 >= 0) & (t0/2.0 < imax)
    print(f"Mass retained: {mass[in_range].sum():.3e} / {mass.sum():.3e} Msun")
    print(f"Entries dropped: {np.sum(~in_range)} / {len(mass)}")

    def age_diagnostics(t0, mass, label):
        t0 = np.asarray(t0); mass = np.asarray(mass)
        print(f"[{label}] entries with age < 0: {(t0 < 0).sum()} of {len(t0)}")
        print(f"[{label}] age min/median/max: {t0.min():.2f} / {np.median(t0):.2f} / {t0.max():.2f} Myr")
        print(f"[{label}] mass frac with age < 2 Myr: {mass[(t0 >= 0) & (t0 < 2)].sum() / mass.sum():.3f}")
        print(f"[{label}] mass frac with age > 98 Myr (dropped): {mass[t0 > 98].sum() / mass.sum():.3f}")

    age_diagnostics(t0, mass, "sim")

    return wav_obs0, a1, b1, y_tot0, redsh0, t0, mass

# def line_emis_sim(ad):
    
if __name__ == "__main__":
    from Fitser_v2 import JWST_disperser as disp
    from sed_cont_comp import sed_cont
    wav_obs0, wav_obs1, a1, b1, y_tot0, y_tot1, run, time0, time1, redsh0, redsh1, ti, sfri, Hredshift, Htime, zs, masses, t0_file, mass_file = sed_cont()

    # my stuff
    ds, wavelengths = sim_load()
    ad = ds.all_data()
    wav_obs0, a1, b1, y_tot0, redsh0, t0_sim, mass_sim = sed_cont_sim(ds=ds)
    disp_name = "prism"
    prism = disp("prism")
    pcent, bflux = prism.binner(y_tot0, wav_obs0[a1:b1])
    fig,axs = plt.subplots(1, 1, figsize=(6, 3.5), dpi=200)
    plt.subplots_adjust(hspace=0.85,top=0.95,right=0.95,bottom=0.13)
    axs.plot(wav_obs0[a1:b1], y_tot0, label=f'(z={redsh0:2.2f})', lw = 1)
    axs.step(pcent, bflux, where = "mid", label = f"Binned Flux in {disp_name} disperser", color = "red", lw = 1)
    axs.plot(wav_obs1[a1:b1], y_tot1, label=f'{run:s} t={time1:3.0f} Myr (z={redsh1:2.2f}) (ricotti file)') #small addition of ricotti to my plot
    axs.set_yscale('log')
    axs.set_xlim(0.2, 8)
    axs.set_ylim(1e-10,1e-3)
    axs.set_xlabel(r"$\lambda_{obs}/\mu$m")
    axs.set_ylabel(r"F$_\nu(\mu Jy)$")
    axs.legend(fontsize="6", loc ="lower right")

    plt.yscale('linear')
    plt.yscale('log')



    edges = np.arange(0, 102, 2.0)
    m_sim,  _ = np.histogram(t0_sim,  bins=edges, weights=mass_sim)
    m_file, _ = np.histogram(t0_file, bins=edges, weights=mass_file)
    plt.figure()
    plt.step(edges[:-1], m_sim,  where='post', label='sim')
    plt.step(edges[:-1], m_file, where='post', label='logSFC')
    plt.yscale('log')
    plt.xlabel('age (Myr)')
    plt.ylabel('mass per bin (Msun)')
    plt.legend()
    print("total in 0-100 Myr:", m_sim.sum(), m_file.sum())
    plt.show()