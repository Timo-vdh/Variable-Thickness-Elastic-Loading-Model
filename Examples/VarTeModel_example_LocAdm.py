# -*- coding: utf-8 -*-
"""
Example runner for the Beuthe (2008) variable-Te model, localized admittance.

Given the observed topography and prescribing no internal density variations 
along with a prescribed fraction of Airy isostasy, this example computes the
localized admittance of several Martian volcanoes.

Different Te inputs can be given by the user. Here, we assume a synthetic two-
step distribution of low Te within the localization window and high Te outside.
"""

import numpy as np
import pyshtools as pysh
from VarTeModel import (VarTeModel, Te_clm_from_indicator, _sh_gaussian_smooth)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================== INPUTS ===================================
lmax   = 50
T_c    = 40.0e3        # reference crustal thickness [m]; dc varies about it
rho_l  = 2900.0        # surface load density   [kg/m3]
rho_c  = 2900.0        # crust density          [kg/m3]
rho_m  = 3500.0        # mantle density         [kg/m3]
E      = 100.0e9       # Young's modulus        [Pa]
nu     = 0.25          # Poisson's ratio

solve_for = 'G_lm'     # solve for the gravity (Geoid)


# ------------------------ elastic thickness input ------------------------
Te_source   = 'twoval'            # 'constant' | 'twoval' | 'map' 
# We assume a simple two-step Te distribution, contrasting inside and outside
# the localization window.
Te_outer = 200.0e3        # [m] 
Te_inner = 20.0e3         # [m] 


# ------------------------ crustal root  input ------------------------
DC_MODE      = 'partial'       # None (uncompensated) | 'airy' | 'partial'
DC_FRACTION  = 0.1             # used by 'partial'
DC_TAPER     = None            # None | 'linear' | 'smooth'
L_TAPER_ONE  = 5               # taper is 1 up to this degree
L_TAPER_ZERO = 30              # taper is 0 from this degree up
DC_FROM_FILE = None            # or a path to an inverse-model export


# ------------------------ numerics ---------------------------------------
iterate   = True
nmax      = 5        # 1 = mass sheet (linear, one solve); > 1 = finite amplitude
delta_max = 1e-8     # convergence threshold [m] on the tracked Moho relief
iter_max  = 300      # Maximum number of iterations

damp      = True     # damping scheme for iterations

grid_res  = 3*lmax   # grid bandwidth for the spatial products (>= 2*lmax)

# =========================================================================


# --------------------------- load the data -------------------------------
pot       = pysh.datasets.Mars.GMM3(lmax=lmax)
topo_clm  = pysh.datasets.Mars.MOLA_shape(lmax=lmax)
R         = topo_clm.coeffs[0, 0, 0]
pot       = pot.change_ref(r0=R)
geoid_clm = pot*R
mass      = pot.gm / pysh.constants.G.value
g0        = pot.gm / R**2

# Set C20 of topo and geoid to {percent_C20}% of its original value'
percent_C20 = 0.0      # scale C20 of topo and geoid
topo_clm.coeffs[0, 2, 0]  *= percent_C20 / 100.0
geoid_clm.coeffs[0, 2, 0] *= percent_C20 / 100.0

# Initialize the model
model = VarTeModel(
    R=R, g0=g0, mass=mass, lmax=lmax, solve_for=solve_for,
    T_c=T_c, rho_l=rho_l, rho_c=rho_c, rho_m=rho_m, E=E, nu=nu,
    grid_expansion_res=grid_res, nmax=nmax,
    delta_max=delta_max,
    iterate=iterate, iter_max=iter_max, damp=damp,
    DC_MODE=DC_MODE, DC_FRACTION=DC_FRACTION, DC_FROM_FILE=DC_FROM_FILE,
    DC_TAPER=DC_TAPER, L_TAPER_ONE=L_TAPER_ONE, L_TAPER_ZERO=L_TAPER_ZERO)

# Set some helper functions
def twostep_Te_clm(case, Te_big, Te_sml, sigma_deg=2.0):
    """Te_sml inside the case's window cap, Te_big outside, Gaussian transition."""
    capwin = pysh.SHWindow.from_cap(theta=case['cap_angle'], lwin=case['lwin'])
    capwin.rotate(clat=case['win_lat'], clon=case['win_lon'], nwinrot=50)
    win = capwin.to_shgrid(itaper=0, lmax=grid_res).data
    indicator = (win > 0.5).astype(float)                            # binary 0/1 mask
    indicator = _sh_gaussian_smooth(indicator, sigma_deg=sigma_deg,  # Gaussian taper
                                    lmax_work=grid_res)
    indicator = np.clip(indicator, 0.0, 1.0)
    Te_clm, _ = Te_clm_from_indicator(indicator, Te_big=Te_big, Te_sml=Te_sml,
                                      lmax_fit=grid_res, verbose=False)
    return Te_clm

def geoid_to_mgal(geoid_coeffs):
    """Geoid [m] -> free-air gravity [mGal], per degree, before windowing."""
    g = pysh.SHCoeffs.from_array(np.array(geoid_coeffs, copy=True))
    l = np.arange(g.lmax + 1).reshape(1, -1, 1)
    g.coeffs *= (g0 / R) * (l + 1) * 1e5
    g.coeffs[:, :2, :] = 0.0
    return g
def loc_spectra(case, topo_km, grav_mgal):
    """Multitaper localized admittance Z and correlation gamma."""
    capwin = pysh.SHWindow.from_cap(theta=case['cap_angle'], lwin=case['lwin'])
    k = capwin.number_concentrated(0.99)          # tapers concentrated above 99%
    if k < 1:
        return None, None, None
    kw = dict(clat=case['win_lat'], clon=case['win_lon'])
    p_topo, _ = capwin.multitaper_spectrum(topo_km, k, **kw)
    p_grav, _ = capwin.multitaper_spectrum(grav_mgal, k, **kw)
    cp, _     = capwin.multitaper_cross_spectrum(topo_km, grav_mgal, k, **kw)
    Z, gam = cp/p_topo, cp/np.sqrt(p_topo*p_grav)
    return np.arange(len(p_topo)), Z, gam


# Specify the localization windows
# Window parameters based on Broquet & Wieczorek (2019)
CASES = [
    dict(label='Elysium rise',  cap_angle=15., lwin=17, win_lat=25.00, win_lon=147.00,
                                  xlim=(17, 105), ylim_Z=(20, 150),  ylim_g=(0.5, 1.05)), 
    dict(label='Alba Mons', cap_angle=15., lwin=17, win_lat=40.30, win_lon=250.24,
                                 xlim=(17, 105), ylim_Z=(20, 150),  ylim_g=(0.5, 1.05)),
    dict(label='Olympus Mons',  cap_angle=15., lwin=17, win_lat=18.50, win_lon=226.00,
                                 xlim=(17, 105), ylim_Z=(50, 200), ylim_g=(0.5, 1.05)),   
    dict(label='Pavonis Mons', cap_angle=10., lwin=26, win_lat=0.90, win_lon=247.50,
                                 xlim=(29, 95), ylim_Z=(120, 190),  ylim_g=(0.5, 1.05)),
    dict(label='Ascraeus Mons', cap_angle=10., lwin=26, win_lat=11.48, win_lon=255.30,
                                 xlim=(29, 95), ylim_Z=(20, 100),  ylim_g=(0.5, 1.05)),  
    dict(label='Tyrrhena Mons', cap_angle=7.,  lwin=37, win_lat=-21.36, win_lon=106.53,
                                 xlim=(37, 105),  ylim_Z=(50, 140), ylim_g=(0.0, 1.05)),
    dict(label='Tharsis Tholus', cap_angle=7.,  lwin=37, win_lat=13.24, win_lon=269.00,
                                 xlim=(37, 105),  ylim_Z=(50, 140), ylim_g=(0.5, 1.05)),      
        ]

# Run the variable Te model for each volcano
twostep_out = {}
for CASE in CASES:
    print(f'{CASE["label"]}: two-step Te = {Te_inner/1e3:.0f}/{Te_outer/1e3:.0f} km')
    Te_clm = twostep_Te_clm(CASE, Te_big=Te_outer, Te_sml=Te_inner)
    model.solve(topo_clm, geoid_clm, Te_clm)
    twostep_out[(CASE["label"], Te_inner, Te_outer)] = model.G_lm.copy()

# Select which volcanoes to plot the admittance of.
# Volcanoes with a high lwin need a high lmax to show up in the spectra!
PLOT_CASES = [
              'Elysium rise',
              'Alba Mons',
              'Olympus Mons',
              'Pavonis Mons',
              # 'Tyrrhena Mons',
              # 'Tharsis Tholus' 
              ]
case_by_label = {c['label']: c for c in CASES}

# Topography relief in km
topo_km = topo_clm/1e3
topo_km.coeffs[0, 0, 0] = 0.0

# Plot admittance and correlation spectra per volcano
fig, axes = plt.subplots(2,2, figsize=(12, 10), 
                         layout='constrained', 
                         squeeze=False)

for row, label in enumerate(PLOT_CASES):
    case = case_by_label[label]
    ax = axes.flat[row]
    ax.set_title(f'{case["label"]}', fontweight='bold')

    # Two-step Te_inner/Te_outer
    out = twostep_out[(case["label"], Te_inner, Te_outer)]
    degrees, admittance_v, correlation_v = loc_spectra(case, topo_km, geoid_to_mgal(out))
    if degrees is None:
        ax.text(0.5, 0.5, 'no taper concentrated above 99 %',
                ha='center', va='center', transform=ax.transAxes)
        continue

    # Set x-axis limits per case
    x0, x1 = case['xlim'][0], min(case['xlim'][1], degrees[-1])
    sel = (degrees >= x0) & (degrees <= x1)
    if x1 <= x0:
        ax.text(0.5, 0.5, f'localized spectrum ends at l = {degrees[-1]}\n'
                          f'(lmax = {lmax}, lwin = {case["lwin"]})',
                ha='center', va='center', transform=ax.transAxes)
        continue
    
    # Plot admittance variable Te
    ax.plot(degrees[sel], admittance_v[sel], color='k', lw=1.6, ls='-')
    ax.set(xlim=(x0, x1), ylim=case['ylim_Z'])
    ax.set_zorder(2)             # admittance drawn on top of correlation
    ax.patch.set_visible(False)   
    
    # Plot correlation variable Te
    axc = ax.twinx()
    axc.plot(degrees[sel], correlation_v[sel], color='0.4', lw=0.9, ls='-', alpha=1.0)
    axc.set_ylim(case['ylim_g'])


for ax in axes[-1, :]:
    ax.set_xlabel('Spherical harmonic degree')
for ax in axes[:, 0]:
    ax.set_ylabel('Admittance (mGal km$^{-1}$)')

handles  = [Line2D([], [], color='k', lw=1.6, ls='-',
                   label=rf'Two-step: $T_e$={Te_inner/1e3:.0f} km inside window, $T_e$={Te_outer/1e3:.0f} km outside')]
handles += [Line2D([], [], color='0.4', ls='-', lw=0.9, alpha=1.0,
                       label=r'Thin lines: correlation $\gamma$ (right axis)')]
fig.legend(handles=handles, loc='outside lower center', ncol=3, frameon=False, fontsize=9.5)
plt.show()

