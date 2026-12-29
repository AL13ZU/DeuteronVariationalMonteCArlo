

import numpy as np
import Functions as f
import pyblock 
from scipy.linalg import eigh


# ==================== PARAMETERS TO CHANGE ====================
#PArameters

alpha = 0.10755511022044087

alg = "Opt_alpha" #Parameter to control witch script I am using, or Opt_alpha or Opt_b,k

b = 0.5092
kappa = 0.5607

s_siz = 2 # s_siz = np.sqrt((1.1 / kappa)**2 + 1.1 * b / kappa) #Step size 2 with the alpha

Steps = 1000000 #Number of steps in wich I do measures

Eq_percentaje = 10 # Wich percentaje of steps 
mode = "g"

autoSelection = True #Autoselection of step size and r_ini

rini = 1
s_siz = 1

Numerical_Calculation = True #Parameter to calculate numerical 1D solution of radial wavefunction


# ==================== AUXILIARY VARIABLES ====================
if mode == "g" and autoSelection:
    s_siz = 0.75 / np.sqrt(alpha) #I divide by alpha to make the step comparable to wavefunctiontypical distance. 
    #By trial and error 0.75 is the best parameter to mantain acceptance in 0.5
    r_ini = np.array([s_siz,0,0])  #Initial vector of Metropolis random walk algorithm. 
elif autoSelection:
    s_siz = np.sqrt((1.1 / kappa)**2 + 1.1 * b / kappa) #I try this step size that seems to work, changing it with k and b to mantain the acceptance in each step
    r_ini = np.array([s_siz, 0.0, 0.0])


# ==================== CORE ALGORITHM ====================
def Metropolis (alpha, r_ini,b,kappa, s_siz, Steps, Eq_percentaje, mode): #I convert this into a function to use it in the alpha optimization

    #Lists AND AUXILIAR VARIABLES to store measures
    Energy = np.empty(Steps, dtype=float)
    Acceptance = np.empty(Steps, dtype=float)
    Distance = np.empty((Steps, 3), dtype=float)
    S_acc = 0 #Steps accepted
    Steps_eq = Steps *Eq_percentaje //100 #Steps to reach equilibrium. 15%

    #METROPOLIS ALGORITHM 


   # Energy_equilibrium = np.empty(Steps_eq)#Code to show energy evolution plots and diferent in equilibrium. Dont use it normaly

    #FIRST I DO EQUILIBRIUM STEPS. APROX 15% OF TOTAL STEPS WITHOUT MEASURES
    for i in range(Steps_eq):

        r_prop = r_ini + f.delta_f(s_siz) #I porpose this vector

        

        #I CALCULATE RATIO SUBSTRACTING EXPONENTS TO PREVENT UNDERFLOW
    
        ratio = f.ratio(r_ini,r_prop,alpha,mode,b,kappa)


        #METROPOLIS QUESTION:
        if ratio > 1:
            r_ini = r_prop #Accept
        elif ratio>f.rng.uniform(0,1):
            r_ini = r_prop #Accept

       # Energy_equilibrium[i]= f.energy(alpha,r_ini, mode, b,kappa) #Code to show energy evolution plots and diferent in equilibrium. Dont use it normaly
        
       # Energy_equilibrium[i]= f.energy(alpha,r_ini, mode, b,kappa) #Code to show energy evolution plots and diferent in equilibrium. Dont use it normaly
        
        #NOW I DO THE MEASURES

    for i in range(Steps):

         r_prop = r_ini + f.delta_f(s_siz) #I porpose this vector

         #I CALCULATE RATIO SUBSTRACTING EXPONENTS TO PREVENT UNDERFLOW
             
         ratio = f.ratio(r_ini,r_prop,alpha,mode,b,kappa)
         

         #METROPOLIS QUESTION: 
         if ratio > 1:
            r_ini = r_prop #Accept
            S_acc += 1 #Update number of steps accepted
         elif ratio>f.rng.uniform(0,1):
             r_ini = r_prop #Accept
             S_acc += 1

         #MEASURE ENERGY   (does not mind if change was accepted or not)
         Energy[i] = f.energy(alpha,r_ini, mode, b,kappa)
         Acceptance[i] = S_acc / (i+1) #I store acceptance. I sum 1 to i because it starts in 0 in the first step
         Distance[i] = r_ini
    return Energy, Acceptance, Distance #Add Energy_equilibrium if I want to see full energy evolution




if __name__ == "__main__":
    Energy, Acceptance, Distance = Metropolis(alpha, r_ini,b,kappa, s_siz, Steps, Eq_percentaje, mode) #Add Energy_equilibrium if I want to see full energy evolution

    #Energy = np.concatenate((Energy_equilibrium, Energy))

# ==================== RESULTS ====================

    f.plot_energy(Energy, alpha,alg) #I plot energy to see if I have reached equilibrium
    f.plot_acceptance(Acceptance, alpha,alg) #I plot acceptance to see if it is between 40 and 60 %


    #I do the block analysis with pyblock

    E_block = pyblock.blocking.reblock(Energy)
    f.plot_blockAnalysis(E_block,alpha,alg) #Plot of the error in function of the block size


    k = pyblock.blocking.find_optimal_block(Steps, E_block) #I automaticly calculate optimal k instead of doing it manualy 
    k_opt = int(k[0])



    r2 = np.sum(Distance**2, axis =1) #I calculate the distance sum the squared coordinates across axis 1

    r_rms = f.rootSquareRadius(r2)

    print("Root mean squared radius =", r_rms, "\n")

    f.plot_r(r2,r_rms,alpha,alg)

    #THe final result is the energy and error of the block analisys with the block size that converges

    if mode == "g":
        e = 3 * f.C * alpha - f.V0 * ((2 * alpha) / (2 * alpha + f.R0**-2)) ** (3 / 2)
        print(
            "Estimated energy:", E_block[k_opt].mean, "+/-", E_block[k_opt].std_err,"with alpha =", alpha, "and k", k, "\n",
            "Analitical energy:", e
        )
    else:
        print(
            "Estimated energy:", E_block[k_opt].mean, "+/-", E_block[k_opt].std_err,"with kappa and b =", kappa," ",b ,"and k", k, "\n"
        )
    
    if Numerical_Calculation == True:
        nPoints = 5000
        rMin = 0.0
        rMax = 50
        r = np.linspace (rMin,rMax,nPoints) #I generate an r Grid
        L = r[1] -r[0] #L is the grid separation

        #NUMERICAL MODEL BENCHMARK. SOLVING OF THE REDUCED RADIAL EQUATION

        #Using discretization of distance and derivation aproximations I can express eq with a H matrix
        diag = (2.0 * f.C) / (L**2) + -f.V0 * np.exp(-(r**2) / (f.R0**2)) #I calculate the diagonal of matrix
        rest = np.full(len(r) - 1, -f.C / (L**2)) #I calculate off fiagonal of matrix

        H = np.diag(diag) + np.diag(rest, k=1) + np.diag(rest, k=-1)#Create the Hamiltonian matrix with the 3 diagonals and rest 0

        eigenvals,eigenvects = eigh(H) #Fint eigenvalues of hamiltonian (energy)

        sol = np.min(eigenvals)
        print("Numerical calculation is:", sol)
        
        #Now I do radial 1D solution of H
        s = np.sqrt(r**2 + b**2)
        waveefunct2 = np.exp(-2.0 * kappa * s)  #Squared wavefunction

        # I calculate the local energy. I not use the function of before to use numpy arrays optimization
        E_loc = -f.C * ((kappa**2 * r**2) / (s**2) - (kappa * b**2) / (s**3) - (2.0 * kappa) / s) -f.V0 * np.exp(-(r**2) / (f.R0**2))
       

        # I calculate the integrals, I sum all the values in numerator and denominator
        weight = (r**2) * waveefunct2
        E_expect = np.sum(weight * E_loc)  / np.sum(weight) 
        print("Numerical energy woth the equaiton", E_expect)
