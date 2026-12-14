import numpy as np
import Functions as f
import Metropolis as m
import pyblock 


# ==================== PARAMETERS TO CHANGE ====================
#PArametersm 

alpha_ini = 0.09
alpha_end = 0.12
AlphaLoop_steps = 500

alpha_0 = 0.105 #Alpha that I use as reference in correlated sampling

alg = "Opt_alpha_corr" #Parameter to control witch script I am using

M_steps = 1000000

mode = "g"

show_theoretical = False

Eq_percentaje = 10 # Wich percentaje of steps 


# ==================== AUXILIARY VARIABLES ====================
#Auxiliar variables
alpha = np.linspace(alpha_ini, alpha_end, AlphaLoop_steps)
Energy_alpha = np.empty(len(alpha)) #Store info of energy of each alpha
Error_Energy_alpha = np.empty(len(alpha)) #Store error
N_eff = np.empty(len(alpha))




r_ini = np.array([1/np.sqrt(2 *alpha_0),1/np.sqrt(2 *alpha_0),1/np.sqrt(2 *alpha_0)]) 
s_siz = 0.75 / np.sqrt(alpha_0)



# ==================== CORE ALGORITHM ====================

#CORRELATED SAMPLING ALGPRITHM
_,Acceptance,Distance = m.Metropolis(alpha_0,r_ini,0,0,s_siz,M_steps,Eq_percentaje, mode)
#I run one time metropolis with the alpha that I want and store the distances

print(f"alpha_0={alpha_0} finished | acc={Acceptance[M_steps//2]:.3f}")


r2 = np.sum(Distance**2, axis =1) #I calculate the distance sum the squared coordinates across axis 1
V = -f.V0 * np.exp(-r2 / (f.R0**2)) #I aslso calculate the potential bcs not depends on alpha. In this way I avoid doing a double loop

#LOOP TO OPTIMIZE ALPHA
for i, a in enumerate(alpha): #I calculate the weights for each alpha and only calculate energy, not running metropolis again

    w = np.exp( 2*(alpha_0-a)*r2) #I calculate the weight
    w_norm = w / np.sum(w) #I normalize it
    
    aux_E = (f.C * (6.0 * a - 4.0 * (a**2) * r2) + V) # I calculate all energyes dor all r at once (this is why I not use the function I had before).

    E = w_norm * aux_E  #As w is nomalized the sum of all of the elements the average

    #Energy_alpha[i] =  np.sum(E)

    # I measure energy with the block treatment bcs correlation variables
    E_block = pyblock.blocking.reblock(E*M_steps) #I calculate the error
    #To do this I calculate with the E but I multiply to M_Steps to scale it to the average which is the
    #Sum of E, because E elements are normlized. M_Steps bcs E has M_Steps elements

    k = pyblock.blocking.find_optimal_block(M_steps, E_block) #I automaticly calculate optimal k instead of doing it manualy 
    k_opt = int(k[0])

    Energy_alpha[i] =  E_block[k_opt].mean
    Error_Energy_alpha[i] = E_block[k_opt].std_err




# ==================== RESULTS ====================
f.plot_EvsAlpha(Energy_alpha, Error_Energy_alpha, alpha, show_theoretical,alg)

best_i = np.argmin(Energy_alpha)

print(f"Best alpha is: {alpha[best_i]} with energy {Energy_alpha[best_i]} +/- { Error_Energy_alpha[best_i]} " )