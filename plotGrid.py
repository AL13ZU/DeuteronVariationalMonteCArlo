import re
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

raw_data = """kappa=0.26, b=0.01 | acc=0.54 | E=-0.441 +/- 0.046 MeV
kappa=0.26, b=0.11 | acc=0.53 | E=-0.469 +/- 0.047 MeV
kappa=0.26, b=0.22 | acc=0.53 | E=-0.471 +/- 0.043 MeV
kappa=0.26, b=0.32 | acc=0.53 | E=-0.426 +/- 0.045 MeV
kappa=0.26, b=0.43 | acc=0.52 | E=-0.409 +/- 0.049 MeV
kappa=0.26, b=0.53 | acc=0.52 | E=-0.475 +/- 0.049 MeV
kappa=0.26, b=0.64 | acc=0.51 | E=-0.323 +/- 0.045 MeV
kappa=0.26, b=0.74 | acc=0.51 | E=-0.334 +/- 0.048 MeV
kappa=0.26, b=0.85 | acc=0.51 | E=-0.375 +/- 0.049 MeV
kappa=0.26, b=0.95 | acc=0.51 | E=-0.252 +/- 0.050 MeV
kappa=0.26, b=1.06 | acc=0.51 | E=-0.303 +/- 0.049 MeV
kappa=0.26, b=1.16 | acc=0.50 | E=-0.285 +/- 0.047 MeV
kappa=0.26, b=1.27 | acc=0.50 | E=-0.207 +/- 0.048 MeV
kappa=0.26, b=1.37 | acc=0.51 | E=-0.287 +/- 0.052 MeV
kappa=0.26, b=1.48 | acc=0.50 | E=-0.161 +/- 0.048 MeV
kappa=0.26, b=1.58 | acc=0.51 | E=-0.060 +/- 0.047 MeV
kappa=0.26, b=1.69 | acc=0.50 | E=-0.213 +/- 0.054 MeV
kappa=0.26, b=1.79 | acc=0.49 | E=-0.161 +/- 0.047 MeV
kappa=0.26, b=1.90 | acc=0.50 | E=-0.071 +/- 0.051 MeV
kappa=0.26, b=2.00 | acc=0.49 | E=-0.133 +/- 0.051 MeV
kappa=0.35, b=0.01 | acc=0.54 | E=-1.132 +/- 0.059 MeV
kappa=0.35, b=0.11 | acc=0.54 | E=-1.090 +/- 0.052 MeV
kappa=0.35, b=0.22 | acc=0.53 | E=-1.238 +/- 0.052 MeV
kappa=0.35, b=0.32 | acc=0.52 | E=-1.100 +/- 0.049 MeV
kappa=0.35, b=0.43 | acc=0.52 | E=-1.038 +/- 0.046 MeV
kappa=0.35, b=0.53 | acc=0.51 | E=-1.036 +/- 0.048 MeV
kappa=0.35, b=0.64 | acc=0.51 | E=-1.107 +/- 0.051 MeV
kappa=0.35, b=0.74 | acc=0.51 | E=-0.942 +/- 0.048 MeV
kappa=0.35, b=0.85 | acc=0.51 | E=-0.971 +/- 0.048 MeV
kappa=0.35, b=0.95 | acc=0.51 | E=-0.886 +/- 0.048 MeV
kappa=0.35, b=1.06 | acc=0.50 | E=-0.904 +/- 0.051 MeV
kappa=0.35, b=1.16 | acc=0.50 | E=-0.893 +/- 0.054 MeV
kappa=0.35, b=1.27 | acc=0.50 | E=-0.662 +/- 0.049 MeV
kappa=0.35, b=1.37 | acc=0.50 | E=-0.650 +/- 0.053 MeV
kappa=0.35, b=1.48 | acc=0.49 | E=-0.703 +/- 0.057 MeV
kappa=0.35, b=1.58 | acc=0.49 | E=-0.584 +/- 0.053 MeV
kappa=0.35, b=1.69 | acc=0.50 | E=-0.500 +/- 0.057 MeV
kappa=0.35, b=1.79 | acc=0.49 | E=-0.426 +/- 0.059 MeV
kappa=0.35, b=1.90 | acc=0.49 | E=-0.469 +/- 0.056 MeV
kappa=0.35, b=2.00 | acc=0.49 | E=-0.330 +/- 0.051 MeV
kappa=0.45, b=0.01 | acc=0.54 | E=-1.810 +/- 0.061 MeV
kappa=0.45, b=0.11 | acc=0.53 | E=-1.678 +/- 0.081 MeV
kappa=0.45, b=0.22 | acc=0.52 | E=-1.883 +/- 0.062 MeV
kappa=0.45, b=0.32 | acc=0.52 | E=-1.710 +/- 0.050 MeV
kappa=0.45, b=0.43 | acc=0.51 | E=-1.710 +/- 0.047 MeV
kappa=0.45, b=0.53 | acc=0.51 | E=-1.655 +/- 0.042 MeV
kappa=0.45, b=0.64 | acc=0.51 | E=-1.657 +/- 0.042 MeV
kappa=0.45, b=0.74 | acc=0.50 | E=-1.570 +/- 0.041 MeV
kappa=0.45, b=0.85 | acc=0.50 | E=-1.559 +/- 0.045 MeV
kappa=0.45, b=0.95 | acc=0.50 | E=-1.539 +/- 0.046 MeV
kappa=0.45, b=1.06 | acc=0.50 | E=-1.366 +/- 0.047 MeV
kappa=0.45, b=1.16 | acc=0.50 | E=-1.231 +/- 0.047 MeV
kappa=0.45, b=1.27 | acc=0.49 | E=-1.374 +/- 0.055 MeV
kappa=0.45, b=1.37 | acc=0.49 | E=-1.176 +/- 0.052 MeV
kappa=0.45, b=1.48 | acc=0.49 | E=-1.212 +/- 0.055 MeV
kappa=0.45, b=1.58 | acc=0.49 | E=-1.167 +/- 0.061 MeV
kappa=0.45, b=1.69 | acc=0.49 | E=-0.892 +/- 0.055 MeV
kappa=0.45, b=1.79 | acc=0.49 | E=-0.970 +/- 0.061 MeV
kappa=0.45, b=1.90 | acc=0.49 | E=-0.901 +/- 0.056 MeV
kappa=0.45, b=2.00 | acc=0.49 | E=-0.804 +/- 0.057 MeV
kappa=0.54, b=0.01 | acc=0.54 | E=-1.882 +/- 0.151 MeV
kappa=0.54, b=0.11 | acc=0.53 | E=-1.917 +/- 0.132 MeV
kappa=0.54, b=0.22 | acc=0.52 | E=-1.971 +/- 0.098 MeV
kappa=0.54, b=0.32 | acc=0.51 | E=-1.941 +/- 0.069 MeV
kappa=0.54, b=0.43 | acc=0.51 | E=-1.952 +/- 0.050 MeV
kappa=0.54, b=0.53 | acc=0.51 | E=-1.995 +/- 0.041 MeV
kappa=0.54, b=0.64 | acc=0.50 | E=-1.977 +/- 0.038 MeV
kappa=0.54, b=0.74 | acc=0.51 | E=-1.999 +/- 0.034 MeV
kappa=0.54, b=0.85 | acc=0.50 | E=-1.867 +/- 0.035 MeV
kappa=0.54, b=0.95 | acc=0.50 | E=-1.861 +/- 0.033 MeV
kappa=0.54, b=1.06 | acc=0.50 | E=-1.775 +/- 0.040 MeV
kappa=0.54, b=1.16 | acc=0.49 | E=-1.711 +/- 0.040 MeV
kappa=0.54, b=1.27 | acc=0.49 | E=-1.647 +/- 0.044 MeV
kappa=0.54, b=1.37 | acc=0.49 | E=-1.539 +/- 0.044 MeV
kappa=0.54, b=1.48 | acc=0.49 | E=-1.409 +/- 0.048 MeV
kappa=0.54, b=1.58 | acc=0.49 | E=-1.356 +/- 0.051 MeV
kappa=0.54, b=1.69 | acc=0.48 | E=-1.462 +/- 0.054 MeV
kappa=0.54, b=1.79 | acc=0.49 | E=-1.290 +/- 0.053 MeV
kappa=0.54, b=1.90 | acc=0.49 | E=-1.084 +/- 0.053 MeV
kappa=0.54, b=2.00 | acc=0.49 | E=-1.235 +/- 0.058 MeV
kappa=0.64, b=0.01 | acc=0.54 | E=-1.353 +/- 0.191 MeV
kappa=0.64, b=0.11 | acc=0.53 | E=-1.450 +/- 0.163 MeV
kappa=0.64, b=0.22 | acc=0.52 | E=-1.699 +/- 0.132 MeV
kappa=0.64, b=0.32 | acc=0.52 | E=-1.571 +/- 0.109 MeV
kappa=0.64, b=0.43 | acc=0.51 | E=-1.744 +/- 0.089 MeV
kappa=0.64, b=0.53 | acc=0.50 | E=-1.837 +/- 0.065 MeV
kappa=0.64, b=0.64 | acc=0.50 | E=-1.906 +/- 0.048 MeV
kappa=0.64, b=0.74 | acc=0.50 | E=-1.877 +/- 0.038 MeV
kappa=0.64, b=0.85 | acc=0.50 | E=-1.901 +/- 0.032 MeV
kappa=0.64, b=0.95 | acc=0.50 | E=-1.910 +/- 0.029 MeV
kappa=0.64, b=1.06 | acc=0.49 | E=-1.954 +/- 0.029 MeV
kappa=0.64, b=1.16 | acc=0.49 | E=-1.878 +/- 0.032 MeV
kappa=0.64, b=1.27 | acc=0.49 | E=-1.835 +/- 0.034 MeV
kappa=0.64, b=1.37 | acc=0.49 | E=-1.767 +/- 0.036 MeV
kappa=0.64, b=1.48 | acc=0.49 | E=-1.733 +/- 0.043 MeV
kappa=0.64, b=1.58 | acc=0.49 | E=-1.693 +/- 0.046 MeV
kappa=0.64, b=1.69 | acc=0.48 | E=-1.566 +/- 0.046 MeV
kappa=0.64, b=1.79 | acc=0.49 | E=-1.480 +/- 0.052 MeV
kappa=0.64, b=1.90 | acc=0.48 | E=-1.492 +/- 0.047 MeV
kappa=0.64, b=2.00 | acc=0.49 | E=-1.387 +/- 0.054 MeV
kappa=0.73, b=0.01 | acc=0.54 | E=0.381 +/- 0.307 MeV
kappa=0.73, b=0.11 | acc=0.53 | E=-0.156 +/- 0.280 MeV
kappa=0.73, b=0.22 | acc=0.52 | E=-0.427 +/- 0.198 MeV
kappa=0.73, b=0.32 | acc=0.52 | E=-0.897 +/- 0.144 MeV
kappa=0.73, b=0.43 | acc=0.50 | E=-0.699 +/- 0.134 MeV
kappa=0.73, b=0.53 | acc=0.50 | E=-1.130 +/- 0.102 MeV
kappa=0.73, b=0.64 | acc=0.50 | E=-1.165 +/- 0.078 MeV
kappa=0.73, b=0.74 | acc=0.50 | E=-1.515 +/- 0.061 MeV
kappa=0.73, b=0.85 | acc=0.49 | E=-1.588 +/- 0.053 MeV
kappa=0.73, b=0.95 | acc=0.49 | E=-1.621 +/- 0.043 MeV
kappa=0.73, b=1.06 | acc=0.49 | E=-1.708 +/- 0.038 MeV
kappa=0.73, b=1.16 | acc=0.48 | E=-1.622 +/- 0.033 MeV
kappa=0.73, b=1.27 | acc=0.49 | E=-1.672 +/- 0.029 MeV
kappa=0.73, b=1.37 | acc=0.49 | E=-1.713 +/- 0.040 MeV
kappa=0.73, b=1.48 | acc=0.48 | E=-1.673 +/- 0.039 MeV
kappa=0.73, b=1.58 | acc=0.49 | E=-1.661 +/- 0.039 MeV
kappa=0.73, b=1.69 | acc=0.48 | E=-1.642 +/- 0.045 MeV
kappa=0.73, b=1.79 | acc=0.48 | E=-1.603 +/- 0.047 MeV
kappa=0.73, b=1.90 | acc=0.48 | E=-1.473 +/- 0.043 MeV
kappa=0.73, b=2.00 | acc=0.48 | E=-1.509 +/- 0.050 MeV
kappa=0.83, b=0.01 | acc=0.54 | E=1.636 +/- 0.322 MeV
kappa=0.83, b=0.11 | acc=0.53 | E=2.144 +/- 0.356 MeV
kappa=0.83, b=0.22 | acc=0.52 | E=1.624 +/- 0.271 MeV
kappa=0.83, b=0.32 | acc=0.51 | E=1.464 +/- 0.235 MeV
kappa=0.83, b=0.43 | acc=0.50 | E=0.937 +/- 0.210 MeV
kappa=0.83, b=0.53 | acc=0.50 | E=0.304 +/- 0.159 MeV
kappa=0.83, b=0.64 | acc=0.49 | E=-0.080 +/- 0.133 MeV
kappa=0.83, b=0.74 | acc=0.49 | E=-0.435 +/- 0.114 MeV
kappa=0.83, b=0.85 | acc=0.49 | E=-0.673 +/- 0.083 MeV
kappa=0.83, b=0.95 | acc=0.49 | E=-0.710 +/- 0.068 MeV
kappa=0.83, b=1.06 | acc=0.49 | E=-1.091 +/- 0.060 MeV
kappa=0.83, b=1.16 | acc=0.49 | E=-1.251 +/- 0.054 MeV
kappa=0.83, b=1.27 | acc=0.48 | E=-1.286 +/- 0.047 MeV
kappa=0.83, b=1.37 | acc=0.49 | E=-1.285 +/- 0.037 MeV
kappa=0.83, b=1.48 | acc=0.48 | E=-1.365 +/- 0.046 MeV
kappa=0.83, b=1.58 | acc=0.49 | E=-1.401 +/- 0.039 MeV
kappa=0.83, b=1.69 | acc=0.49 | E=-1.406 +/- 0.044 MeV
kappa=0.83, b=1.79 | acc=0.49 | E=-1.366 +/- 0.045 MeV
kappa=0.83, b=1.90 | acc=0.48 | E=-1.386 +/- 0.047 MeV
kappa=0.83, b=2.00 | acc=0.48 | E=-1.461 +/- 0.046 MeV
kappa=0.92, b=0.01 | acc=0.53 | E=6.176 +/- 0.638 MeV
kappa=0.92, b=0.11 | acc=0.53 | E=5.129 +/- 0.468 MeV
kappa=0.92, b=0.22 | acc=0.52 | E=5.089 +/- 0.392 MeV
kappa=0.92, b=0.32 | acc=0.51 | E=3.495 +/- 0.338 MeV
kappa=0.92, b=0.43 | acc=0.51 | E=2.640 +/- 0.272 MeV
kappa=0.92, b=0.53 | acc=0.50 | E=2.337 +/- 0.210 MeV
kappa=0.92, b=0.64 | acc=0.50 | E=1.817 +/- 0.196 MeV
kappa=0.92, b=0.74 | acc=0.49 | E=1.084 +/- 0.142 MeV
kappa=0.92, b=0.85 | acc=0.49 | E=0.678 +/- 0.139 MeV
kappa=0.92, b=0.95 | acc=0.49 | E=0.345 +/- 0.108 MeV
kappa=0.92, b=1.06 | acc=0.48 | E=-0.008 +/- 0.083 MeV
kappa=0.92, b=1.16 | acc=0.49 | E=-0.522 +/- 0.080 MeV
kappa=0.92, b=1.27 | acc=0.49 | E=-0.465 +/- 0.067 MeV
kappa=0.92, b=1.37 | acc=0.49 | E=-0.686 +/- 0.064 MeV
kappa=0.92, b=1.48 | acc=0.49 | E=-0.799 +/- 0.053 MeV
kappa=0.92, b=1.58 | acc=0.49 | E=-0.898 +/- 0.052 MeV
kappa=0.92, b=1.69 | acc=0.48 | E=-1.076 +/- 0.049 MeV
kappa=0.92, b=1.79 | acc=0.48 | E=-1.053 +/- 0.051 MeV
kappa=0.92, b=1.90 | acc=0.48 | E=-1.061 +/- 0.049 MeV
kappa=0.92, b=2.00 | acc=0.48 | E=-1.117 +/- 0.050 MeV
kappa=1.02, b=0.01 | acc=0.54 | E=10.816 +/- 0.721 MeV
kappa=1.02, b=0.11 | acc=0.52 | E=8.629 +/- 0.590 MeV
kappa=1.02, b=0.22 | acc=0.51 | E=8.957 +/- 0.477 MeV
kappa=1.02, b=0.32 | acc=0.50 | E=7.340 +/- 0.402 MeV
kappa=1.02, b=0.43 | acc=0.50 | E=6.304 +/- 0.332 MeV
kappa=1.02, b=0.53 | acc=0.50 | E=4.718 +/- 0.287 MeV
kappa=1.02, b=0.64 | acc=0.49 | E=3.961 +/- 0.268 MeV
kappa=1.02, b=0.74 | acc=0.49 | E=2.948 +/- 0.220 MeV
kappa=1.02, b=0.85 | acc=0.48 | E=2.642 +/- 0.181 MeV
kappa=1.02, b=0.95 | acc=0.49 | E=1.935 +/- 0.153 MeV
kappa=1.02, b=1.06 | acc=0.48 | E=1.252 +/- 0.134 MeV
kappa=1.02, b=1.16 | acc=0.48 | E=0.954 +/- 0.115 MeV
kappa=1.02, b=1.27 | acc=0.48 | E=0.501 +/- 0.108 MeV
kappa=1.02, b=1.37 | acc=0.48 | E=0.193 +/- 0.095 MeV
kappa=1.02, b=1.48 | acc=0.48 | E=-0.013 +/- 0.082 MeV
kappa=1.02, b=1.58 | acc=0.48 | E=-0.271 +/- 0.070 MeV
kappa=1.02, b=1.69 | acc=0.48 | E=-0.385 +/- 0.067 MeV
kappa=1.02, b=1.79 | acc=0.48 | E=-0.536 +/- 0.066 MeV
kappa=1.02, b=1.90 | acc=0.48 | E=-0.607 +/- 0.059 MeV
kappa=1.02, b=2.00 | acc=0.48 | E=-0.719 +/- 0.058 MeV
kappa=1.12, b=0.01 | acc=0.54 | E=14.004 +/- 0.816 MeV
kappa=1.12, b=0.11 | acc=0.52 | E=15.131 +/- 0.783 MeV
kappa=1.12, b=0.22 | acc=0.51 | E=13.791 +/- 0.643 MeV
kappa=1.12, b=0.32 | acc=0.50 | E=11.557 +/- 0.544 MeV
kappa=1.12, b=0.43 | acc=0.50 | E=9.092 +/- 0.425 MeV
kappa=1.12, b=0.53 | acc=0.49 | E=8.020 +/- 0.362 MeV
kappa=1.12, b=0.64 | acc=0.49 | E=6.660 +/- 0.298 MeV
kappa=1.12, b=0.74 | acc=0.49 | E=5.197 +/- 0.262 MeV
kappa=1.12, b=0.85 | acc=0.49 | E=4.376 +/- 0.231 MeV
kappa=1.12, b=0.95 | acc=0.49 | E=3.812 +/- 0.206 MeV
kappa=1.12, b=1.06 | acc=0.48 | E=2.868 +/- 0.180 MeV
kappa=1.12, b=1.16 | acc=0.49 | E=2.255 +/- 0.153 MeV
kappa=1.12, b=1.27 | acc=0.48 | E=1.932 +/- 0.131 MeV
kappa=1.12, b=1.37 | acc=0.48 | E=1.455 +/- 0.127 MeV
kappa=1.12, b=1.48 | acc=0.48 | E=0.853 +/- 0.109 MeV
kappa=1.12, b=1.58 | acc=0.48 | E=0.695 +/- 0.105 MeV
kappa=1.12, b=1.69 | acc=0.49 | E=0.395 +/- 0.096 MeV
kappa=1.12, b=1.79 | acc=0.48 | E=0.149 +/- 0.083 MeV
kappa=1.12, b=1.90 | acc=0.48 | E=-0.044 +/- 0.077 MeV
kappa=1.12, b=2.00 | acc=0.48 | E=-0.163 +/- 0.068 MeV"""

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

vmin, vmax = -2.0, -1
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
