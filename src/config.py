import pandas as pd
from scipy.stats import chi2

# -----------------------------
# 1. DIRECTORY CONFIG
# -----------------------------
DATA_PATH = "data/sample_nerrs_data.csv"
FIGURES_PATH = "figures/"
RESULTS_PATH = "results/output_summary.txt"

# -----------------------------
# 2. ALGORITHM PARAMETERS
# -----------------------------
# Assuming 30-min data (2 samples/hour)
WINDOW = 48 * 2   # 48 hours → 2 samples/hour
LAMBDA = 0.01     # Regularization constant
K = 3             # Persistence (consecutive samples)
SLOPE_WINDOW = 5  # Samples for trend analysis (~150 min)

# BIOPHYSICAL THRESHOLDS
DO_DROP_THRESH = -0.15   # mg/L per step (decreasing DO)
TURB_RISE_THRESH = 0.3   # NTU per step (increasing Turbidity)

# STATISTICAL THRESHOLDS
# chi-square threshold (df = 4 sensors: DO, Turb, Temp, pH)
CHI_THRESH = chi2.ppf(0.999, df=4)  # ≈ 18.47

# -----------------------------
# 3. FEATURE NAMES
# -----------------------------
FEATURES = ["DO", "Turb", "Temp", "pH"]

# -----------------------------
# 4. PLOTTING STYLE (IEEE)
# -----------------------------
IEEE_STYLE = {
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
}
