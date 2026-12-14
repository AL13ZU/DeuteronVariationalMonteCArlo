
import numpy as np
import matplotlib.pyplot as plt

# ==================== PARAMETERS TO CHANGE ====================
#DEFINE UNIVERSAL CONSTANTS
C = 41.47 #MeV fm^2
R0 = 1.5 #fm
V0 = 70.904 #MeV

# ==================== AUXILIARY VARIABLES ====================
#SELECT RANDOM DELTA VECTOR

rng = np.random.default_rng() #Inizialize generator

def delta_f (s_size):
    return rng.uniform(-s_size, s_size, size=3) #return a R3 vector with components selected randomply between -S and +S



# ==================== CORE ALGORITHM ====================
#WAVEFUNCTION

def ratio (r_ini, r_prop, alpha, mode = "g" , b = 0 , k = 0):
    """Input, r_ini, r_prop , alpha,  mode (g gaussian function, any other thing gives other function), k. b """

    r2_ini = np.dot(r_ini, r_ini) #Calculate module squared
    r2_prop = np.dot(r_prop, r_prop)

    
    if mode == "g":
        return np.exp( alpha * 2*(r2_ini - r2_prop)) #I use properties of exponentials to not compute separate exponentials
    else:   
        b2 = b*b                                                               #but to sibstract exponent and then do exp to prevent underflow
        return np.exp( k *2* (np.sqrt(r2_ini + (b2))- np.sqrt(r2_prop + (b2))))
    


def energy (alpha, r, mode = "g" , b = 0, k = 0):
    """Input , alpha, r,  mode (g gaussian function, any other thing gives other function) , s,b"""
    mod = np.linalg.norm(r)
    if mode == "g":
         return C * (6 * alpha - 4 * (alpha**2) * (mod**2)) - V0 * np.exp(-((mod / R0) ** 2))
    else:
        s = np.sqrt(mod*mod + b*b)
        bracket = ((k**2) * (mod**2)) / (s**2) - (k * (b**2)) / (s**3) - (2 * k) / s
        return -C * bracket - V0 * np.exp(-((mod / R0) ** 2))
        

def rootSquareRadius (r2):
    """Input, distance array, output the root square radius"""
    return np.sqrt(np.mean(r2))




    

# ==================== RESULTS ====================
#Functions for plotting
def plot_blockAnalysis (E_block,alpha,alg):
    """Plot of the error in function of the block size to estimate the optimun """
    #I extract the data to see in wich block size the error converges and see the results of that block size analisys
    #pyblock iterates block analisys with different blocks size so I extract the values for each block size

    block_sizes = [2**b.block for b in E_block] #Size of the blocks in each iteration
    std_errs = [b.std_err for b in E_block] #Standart error of the energy measure in each
    std_err_errs = [b.std_err_err for b in E_block] #error in determination of error

    #PLOT 
    plt.errorbar(block_sizes, std_errs, yerr=std_err_errs, fmt="o-", capsize=3)
    plt.xscale("log", base=2)
    plt.xlabel("Size of block ($2^k$)")
    plt.ylabel("Energy standart error, $\\sigma_{\\bar{E}}$ (MeV)")
    plt.title("Block error analisys")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"BlockAnalisys_alpha_{alpha}_{alg}.png", dpi=300, bbox_inches="tight") 
    plt.close()

def plot_energy(Energy, alpha, alg):
    e_ref = 3 * C * alpha - V0 * ((2 * alpha) / (2 * alpha + R0**-2)) ** (3 / 2) #Reference enegy with eq 11 of the instructions document

    plt.plot(np.arange(len(Energy)), Energy, label="VMC Energy")
    plt.axhline(e_ref, color="red", linestyle="--", label=f"Ref: {e_ref:.4f}")
    plt.xlabel("Variational MC step")
    plt.ylabel("Local Energy")
    plt.title(f"Energy evolution with iterations with alpha = {alpha}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(f"EnrgyPlot_alpha_{alpha}_{alg}.png", dpi=300, bbox_inches="tight")
    plt.close()
 

def plot_acceptance(Acceptance, alpha,alg):
    plt.plot(np.arange(len (Acceptance)),Acceptance, marker="o")
    plt.xlabel("Variational MC step")
    plt.ylabel("Acceptance")
    plt.title(f"Acceptance evolution with iterations with alpha = {alpha}")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"AcceptancePlot_alpha_{alpha}_{alg}.png", dpi=300, bbox_inches="tight") 
    plt.close()

def plot_EvsAlpha(Energy, E_errors, alpha, show_theoretical = False, alg = ""):
    """ Input: Energy measures, errors in energy, alpha array and True or False depending if you want to see theoretical cirve or not"""


    plt.errorbar(alpha,Energy,E_errors, fmt="o-", mfc="crimson", mec="crimson", capsize=3, label="VMC")

    if show_theoretical == True: #Show theoretical curve
        alphaSpace = np.linspace(alpha[0], alpha[-1],1000)
        ETheoretical = [3 * C * a - V0 * ((2 * a) / (2 * a + R0**-2)) ** (3 / 2) for a in alphaSpace]
        plt.plot(alphaSpace, ETheoretical, "--", zorder=5, label=r"Analytical $E_G(\alpha)$")
        plt.legend()

    plt.xlabel("Alpha")
    plt.ylabel("Energy")
    plt.title(f"Change in energy with alpha")
    plt.grid(True, alpha=0.3)
    plt.savefig(f"EvsAlpha_{alg}.png", dpi=300, bbox_inches="tight") 
    plt.close()

def plot_r(r2, r_rms,alpha, alg):

    Funct = np.sqrt(r2)   
    #I calculate the max and min distance to sat scale

    
    #Funct = [r/ (4 *np.pi* r *r) for r in Funct] #I divide by that factor to obtain the probability distribution, bcs the sample does not have into account that a bigger r has a bigger shell where the point can land
    r_min = np.nanmin(Funct)
    r_max = np.nanmax(Funct)
    plt.hist(Funct, bins = 50, range = (r_min,r_max),density = True,alpha=0.75, edgecolor="black",linewidth=0.4)#Density true to normalize
    plt.xlabel("r. Proton distance")
    plt.ylabel("Frequency")

    plt.axvline(r_rms,color="crimson",linestyle="--",linewidth=2.0,zorder=5,label=rf"RMS radius = {r_rms:.3f} fm") #Plot the reference line with root means square
    plt.legend(loc="upper right")
    plt.savefig(f"HistogramR_{alg}_{alpha}.png")
    plt.close()
    