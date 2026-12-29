import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pyblock
import Functions as f
import Metropolis as m
# ==================== PARAMETERS TO CHANGE ====================
#PArameters



kappa_0 = 0.54
b_0 = 0.64


b_ini = 0.11 #Not start in 0 bcs then I will have singulatities in energy if r = 0
k_ini = 0.4

b_end = 0.87
k_end = 1.116

N_b_changes = 100  #Number of times I change variables (Number of steps in loop)
N_k_changes = 50


M_steps = 100000


Eq_percentaje = 10 # Wich percentaje of steps 



# ==================== AUXILIARY VARIABLES ====================
#Auxiliar variables


mode = "k"

s_siz_b = (b_end -b_ini) // N_b_changes
s_siz_k = (k_end -k_ini) // N_k_changes



# I define the grid
b_vals = np.linspace(b_ini, b_end, N_b_changes)  
kappa_vals     = np.linspace(k_ini, k_end, N_k_changes) 

Energy   = np.empty((len(kappa_vals), len(b_vals))) #I create square grids for the energy and the errors
Error = np.empty((len(kappa_vals), len(b_vals)))


s_siz = np.sqrt((1.1 / kappa_0)**2 + 1.1 * b_0 / kappa_0) #I try this step size that seems to work, changing it with k and b to mantain the acceptance in each step
r_ini = np.array([s_siz, 0.0, 0.0])  #I start in a point where wavefunction is not small


# ==================== CORE ALGORITHM ====================
#CORRELATED PROGRAM

_,Acceptance,Distance = m.Metropolis(0,r_ini,b_0,kappa_0,s_siz,M_steps,Eq_percentaje, mode) #Precalculate r


#I follow same logic as with opt alpha but changing b and kappa
r2 = np.sum(Distance**2, axis =1) #I calculate the distance sum the squared coordinates across axis 1
V = -f.V0 * np.exp(-r2 / (f.R0**2)) 

for i, kappa in enumerate(kappa_vals): #Use enumerate to keep track of kappa value and index to store the info 
    print(i)
    for j, b in enumerate(b_vals):

        w = np.exp( 2*(kappa_0 *np.sqrt(r2+(b_0*b_0))- kappa *np.sqrt(r2+(b*b))))
        w_norm = w / np.sum(w) #I normalize it

        s = np.sqrt(r2+ b*b)

        aux_E = -f.C * ((kappa**2 * r2) / (s**2) - (kappa * b**2) / (s**3) - (2.0 * kappa) / s ) + V
        
        E = w_norm * aux_E  #As w is nomalized the sum of all of the elements the average
        
        #Energy_alpha[i] =  np.sum(E)
        
        # I measure energy with the block treatment bcs correlation variables
        E_block = pyblock.blocking.reblock(E*M_steps) #I calculate the error
        #To do this I calculate with the E but I multiply to M_Steps to scale it to the average which is the
        #Sum of E, because E elements are normlized. M_Steps bcs E has M_Steps elements
        
        k = pyblock.blocking.find_optimal_block(M_steps, E_block) #I automaticly calculate optimal k instead of doing it manualy 
        k_opt = int(k[0])
        
        Energy[i,j] =  E_block[k_opt].mean
        Error[i,j] = E_block[k_opt].std_err



# ==================== RESULTS ====================
# --- Plot 2D grid with (kappa_0, b_0) marked ---
fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

vmin = float(np.nanmin(Energy))
vmax = float(np.nanmax(Energy))

# Center at 0 MeV if energies span both negative and positive values
if vmin < 0.0 < vmax:
    norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
    mesh = ax.pcolormesh(
        b_vals,
        kappa_vals,
        Energy,
        cmap="RdBu_r",
        norm=norm,
        shading="auto",
        edgecolors="white",
        linewidth=0.5,
    )
else:
    mesh = ax.pcolormesh(
        b_vals,
        kappa_vals,
        Energy,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        shading="auto",
        edgecolors="white",
        linewidth=0.5,
    )

# Mark the reference sampling point (b_0, kappa_0)
ax.scatter(
    [b_0],
    [kappa_0],
    color="lime",
    edgecolor="black",
    s=90,
    zorder=5,
    label=rf"Sampling point $(b_0={b_0:.2f}, \kappa_0={kappa_0:.2f})$",
)

cbar = fig.colorbar(mesh, ax=ax, pad=0.02)
cbar.set_label(r"Energy $E$ (MeV)", fontsize=11)

ax.set_xlabel(r"Parameter $b$", fontsize=11)
ax.set_ylabel(r"Parameter $\kappa$", fontsize=11)
ax.set_title(r"Variational Energy Grid $E(\kappa, b)$", fontsize=13)

ax.set_xticks(b_vals[::2])
ax.set_xticklabels([f"{val:.2f}" for val in b_vals[::2]], rotation=45, ha="right")
ax.set_yticks(kappa_vals)
ax.set_yticklabels([f"{val:.2f}" for val in kappa_vals])
ax.legend(loc="best", fontsize=9)

plt.tight_layout()
plt.savefig("energy_grid_kappa_b_corr.png", dpi=300, bbox_inches="tight")

# --- Find and print the optimum b and kappa ---
best_i, best_j = np.unravel_index(np.argmin(Energy), Energy.shape)
best_kappa = kappa_vals[best_i]
best_b = b_vals[best_j]
best_E = Energy[best_i, best_j]
best_err = Error[best_i, best_j]


# --- 1D slices through the optimum (best_kappa, best_b) ---
fig, (ax_b, ax_k) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

# Left: E(b) at fixed optimum kappa = best_kappa
ax_b.errorbar(
    b_vals,
    Energy[best_i, :],
    yerr=Error[best_i, :],
    fmt="o-",
    color="royalblue",
    mfc="crimson",
    mec="crimson",
    ecolor="navy",
    capsize=3,
    markersize=5,
    label=rf"$E(b)$ at $\kappa_{{\mathrm{{opt}}}} = {best_kappa:.3f}$",
)
ax_b.scatter(
    [best_b],
    [best_E],
    color="gold",
    edgecolor="black",
    s=90,
    zorder=6,
    label=rf"Optimum $b_{{\mathrm{{opt}}}} = {best_b:.3f}$",
)
ax_b.set_xlabel(r"Parameter $b$", fontsize=11)
ax_b.set_ylabel(r"Energy $E$ (MeV)", fontsize=11)
ax_b.set_title(rf"1D Slice $E(b)$ at $\kappa = {best_kappa:.3f}$", fontsize=12)
ax_b.grid(True, alpha=0.3)
ax_b.legend(fontsize=9)

# Right: E(kappa) at fixed optimum b = best_b
ax_k.errorbar(
    kappa_vals,
    Energy[:, best_j],
    yerr=Error[:, best_j],
    fmt="s-",
    color="royalblue",
    mfc="crimson",
    mec="crimson",
    ecolor="navy",
    capsize=3,
    markersize=5,
    label=rf"$E(\kappa)$ at $b_{{\mathrm{{opt}}}} = {best_b:.3f}$",
)
ax_k.scatter(
    [best_kappa],
    [best_E],
    color="gold",
    edgecolor="black",
    s=90,
    zorder=6,
    label=rf"Optimum $\kappa_{{\mathrm{{opt}}}} = {best_kappa:.3f}$",
)
ax_k.set_xlabel(r"Parameter $\kappa$", fontsize=11)
ax_k.set_ylabel(r"Energy $E$ (MeV)", fontsize=11)
ax_k.set_title(rf"1D Slice $E(\kappa)$ at $b = {best_b:.3f}$", fontsize=12)
ax_k.grid(True, alpha=0.3)
ax_k.legend(fontsize=9)

plt.tight_layout()
plt.savefig("optimum_1d_slices.png", dpi=300, bbox_inches="tight")


print(
    f"Optimum values: kappa = {best_kappa:.6f}, b = {best_b:.6f} | "
    f"E_min = {best_E:.4f} +/- {best_err:.4f} MeV"
)


