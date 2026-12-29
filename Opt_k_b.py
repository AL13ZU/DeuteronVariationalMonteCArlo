import numpy as np
import pyblock
import Functions as f
import Metropolis as m
# ==================== PARAMETERS TO CHANGE ====================
#PArameters


b_ini = 0.01 #Not start in 0 bcs then I will have singulatities in energy if r = 0
k_ini = 0.256

b_end = 2
k_end = 1.116

N_b_changes = 20  #Number of times I change variables (Number of steps in loop)
N_k_changes = 10


M_steps = 100000


Eq_percentaje = 10 # Wich percentaje of steps 




# ==================== AUXILIARY VARIABLES ====================
#Auxiliar variables

s_siz_b = (b_end -b_ini) // N_b_changes
s_siz_k = (k_end -k_ini) // N_k_changes




# I define the grid
b_vals = np.linspace(b_ini, b_end, N_b_changes)  
kappa_vals     = np.linspace(k_ini, k_end, N_k_changes) 

Energy   = np.empty((len(kappa_vals), len(b_vals))) #I create square grids for the energy and the errors
Error = np.empty((len(kappa_vals), len(b_vals)))

mode = "k"


# ==================== CORE ALGORITHM ====================
#I will change k, change b in loops and then let it reach to equilibrium

for i, kappa in enumerate(kappa_vals): #Use enumerate to keep track of kappa value and index to store the info 


    for j, b in enumerate(b_vals):
        s_siz = np.sqrt((1.1 / kappa)**2 + 1.1 * b / kappa) #I try this step size that seems to work, changing it with k and b to mantain the acceptance in each step
        r_ini = np.array([s_siz, 0.0, 0.0])  #I start in a point where wavefunction is not small
        E, Acceptance, Distance = m.Metropolis(0, r_ini,b, kappa,s_siz,M_steps,Eq_percentaje,mode)


        # Calculate errors as in opt alpha
        E_block = pyblock.blocking.reblock(E)
        k = pyblock.blocking.find_optimal_block(M_steps, E_block)
        k_opt = int(k[0])

        if i == 3 & j == 3:
            f.plot_energy(E,0,"E_b_k")

        Energy[i, j]   = E_block[k_opt].mean
        Error[i, j] = E_block[k_opt].std_err

        # ==================== RESULTS ====================
        print(f"kappa={kappa:.2f}, b={b:.2f} | acc={Acceptance[M_steps//2]:.2f} | E={Energy[i, j]:.3f} +/- {Error[i, j]:.3f} MeV") #I print the acceptance in each step. As acceptance in long run is almost constant I select a value of accceptance array in the mid of the metropolis simulation



# I plot energy in one step of the loop to see if it behaves well




#I find where energy is negative or with lower values to then focus the search in there
neg_mask = (Energy -Error +0.9) < 0 #I create bolean condition of vauel wich the possible enrgy can be less than 0

if np.any(neg_mask):
    neg_i, neg_j = np.where(neg_mask) #Get indexes that satisfy energy negative

    kappa_neg = kappa_vals[neg_i]
    b_neg = b_vals[neg_j]

    print( #I print the region in which energy is negative
        f"\nNegative energy region (E < 0): "
        f"kappa in [{kappa_neg.min():.3f}, {kappa_neg.max():.3f}], "
        f"b in [{b_neg.min():.3f}, {b_neg.max():.3f}] "
        f"({np.sum(neg_mask)} grid points)"
    )
else:
    print("\nNo negative energy points found in the current (kappa, b) grid.")




best_i, best_j = np.unravel_index(np.argmin(Energy), Energy.shape) #I find the minimun indexes

print(

f"\nMinimun in: kappa = {kappa_vals[best_i]:.3f}, b = {b_vals[best_j]:.3f}, "

f"E = {Energy[best_i, best_j]:.4f} +/- {Error[best_i, best_j]:.4f} MeV"

)