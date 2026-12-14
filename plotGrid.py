import re
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

raw_data = """

"""

# 1. Parse each line into (kappa, b, acc, E, error)
pattern = re.compile(
    r"kappa\s*=\s*([+-]?\d*\.?\d+)\s*,\s*b\s*=\s*([+-]?\d*\.?\d+)\s*\|\s*"
    r"acc\s*=\s*([+-]?\d*\.?\d+)\s*\|\s*E\s*=\s*([+-]?\d*\.?\d+)\s*\+/-\s*"
    r"([+-]?\d*\.?\d+)\s*MeV"
)

records = []
for line in raw_data.strip().splitlines():
    match = pattern.search(line)
    if match:
        k_val, b_val, acc_val, e_val, err_val = map(float, match.groups())
        records.append((k_val, b_val, acc_val, e_val, err_val))

# 2. Extract sorted unique parameter values and populate the 2D grid
kappas = np.array(sorted({r[0] for r in records}))
bs = np.array(sorted({r[1] for r in records}))

E_grid = np.full((len(kappas), len(bs)), np.nan)
Err_grid = np.full((len(kappas), len(bs)), np.nan)

for k_val, b_val, _, e_val, err_val in records:
    i = np.where(kappas == k_val)[0][0]
    j = np.where(bs == b_val)[0][0]
    E_grid[i, j] = e_val
    Err_grid[i, j] = err_val

# 3. Plot grid: blue = more negative, red = more positive, centered at 0 MeV
fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

vmin, vmax = 0, 5
# Use "Blues_r" so deeper negative values (-2 MeV) are dark blue and 0 MeV is light blue/white
mesh = ax.pcolormesh(
    bs,
    kappas,
    E_grid,
    cmap="Blues_r",
    vmin=vmin,
    vmax=vmax,
    shading="auto",
    edgecolors="white",
    linewidth=0.5,
)

cbar = fig.colorbar(mesh, ax=ax, pad=0.02, extend="both")
cbar.set_label(r"Energy $E$ (MeV)", fontsize=11)

ax.set_xlabel(r"Parameter $b$", fontsize=11)
ax.set_ylabel(r"Parameter $\kappa$", fontsize=11)
ax.set_title(r"Variational Energy Grid $E(\kappa, b)$ focused on $[-2, 0]$ MeV", fontsize=13)

ax.set_xticks(bs[::2])
ax.set_xticklabels([f"{val:.2f}" for val in bs[::2]], rotation=45, ha="right")
ax.set_yticks(kappas)
ax.set_yticklabels([f"{val:.2f}" for val in kappas])

plt.tight_layout()
plt.savefig("energy_grid_neg2_to_0.png", dpi=300, bbox_inches="tight")
