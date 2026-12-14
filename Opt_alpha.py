import numpy as np
import Functions as f
import Metropolis as m
import pyblock 


# ==================== PARAMETERS TO CHANGE ====================
#PArametersm 

alpha_ini = 0.07
alpha_end = 0.14
AlphaLoop_steps = 250

alg = "Opt_alpha_zoom" #Parameter to control witch script I am using



M_steps = 100000

mode = "g"

show_theoretical = True


Eq_percentaje = 10 # Wich percentaje of steps 
#I use same variables than in optimization of r with only one alpha bcs in metropolis.py I am reaching correctly to equilibrium with this parameters



# ==================== AUXILIARY VARIABLES ====================
#Auxiliar variables

alpha = np.linspace(alpha_ini, alpha_end, AlphaLoop_steps)

Energy_alpha = np.empty(len(alpha)) #Store info of energy of each alpha
Error_Energy_alpha = np.empty(len(alpha)) #Store error



b_ini = 0 #I put this so variables are declared when calling metropolis
k_ini = 0
b_step = 0.1
k_step = 0.1




# ==================== CORE ALGORITHM ====================
#LOOP TO OPTIMIZE ALPHA
for i, a in enumerate(alpha): #I change alpha, and see optimun energy for that alpha, then change alpha again and find optimun and iterate

    r_ini = np.array([1/np.sqrt(2 *a),1/np.sqrt(2 *a),1/np.sqrt(2 *a)])  #I use same vector used in optimization with only one alpha bcs the termalization worked correctly
    s_siz = 0.75 / np.sqrt(a)
    Energy, Acceptance, Distance = m.Metropolis(a, r_ini,b_ini,k_ini,s_siz,M_steps,Eq_percentaje, mode) #I calculate metropolis

    print(len(Energy))
    print("Iteration", i)

    # I measure energy with the block treatment bcs correlation variables
    E_block = pyblock.blocking.reblock(Energy)

    k = pyblock.blocking.find_optimal_block(M_steps, E_block) #I automaticly calculate optimal k instead of doing it manualy 
    k_opt = int(k[0])

    Energy_alpha[i] =  E_block[k_opt].mean
    Error_Energy_alpha[i] = E_block[k_opt].std_err

    print (f"alpha={a:.2f} | acc={Acceptance[M_steps//2]:.2f}" ) #I print the acceptance in each step. As acceptance in long run is almost constant I select a value of accceptance array in the mid of the metropolis simulation


# ==================== RESULTS ====================
f.plot_EvsAlpha(Energy_alpha, Error_Energy_alpha, alpha, show_theoretical)

best_i = np.argmin(Energy_alpha)

print(f"Best alpha is: {alpha[best_i]} with energy {Energy_alpha[best_i]} +/- { Error_Energy_alpha[best_i]} " )