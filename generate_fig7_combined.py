import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. LOAD DATA
df = pd.read_csv("data.csv", parse_dates=["time"])
df = df.sort_values("time").reset_index(drop=True)
df = df.rename(columns={"time": "timestamp", "Turbidity": "Turb"})
df = df.dropna(subset=["DO", "Turb", "Temp", "pH"]).reset_index(drop=True)

WINDOW = 96
LAMBDA = 0.01

features = ["DO", "Turb", "Temp", "pH"]
rolling_mean = df[features].rolling(WINDOW, min_periods=WINDOW).mean()
rolling_std  = df[features].rolling(WINDOW, min_periods=WINDOW).std()
Z = (df[features] - rolling_mean) / (rolling_std + 1e-6)

# Compute D2 for a stable subset
start_calc = WINDOW
end_calc = min(3000, len(df))
D2 = np.full(len(df), np.nan)

for i in range(start_calc, end_calc):
    window_data = Z.iloc[i-WINDOW:i].dropna()
    if len(window_data) < WINDOW: continue
    mu = window_data.mean().values
    cov = np.cov(window_data.values.T)
    cov_reg = cov + LAMBDA * np.eye(len(features))
    try:
        inv_cov = np.linalg.inv(cov_reg)
    except:
        continue
    x = Z.iloc[i].values
    if np.any(np.isnan(x)): continue
    diff = x - mu
    D2[i] = diff.T @ inv_cov @ diff

df["D2"] = D2

# Find max D2 in the computed range avoiding edges
valid_d2 = df["D2"].iloc[start_calc+50 : end_calc-50]

if valid_d2.isna().all():
    idx = 1000 # fallback
else:
    idx = valid_d2.idxmax()

window_size = 20
zoom = df.iloc[idx-window_size : idx+window_size].copy()

zoom['DO_norm'] = (zoom['DO'] - zoom['DO'].mean()) / zoom['DO'].std()
zoom['Turb_norm'] = (zoom['Turb'] - zoom['Turb'].mean()) / zoom['Turb'].std()

plt.figure(figsize=(10,4))
plt.plot(zoom['timestamp'], zoom['DO_norm'], label='DO (norm)', linewidth=1.5, color='royalblue')
plt.plot(zoom['timestamp'], zoom['Turb_norm'], label='Turbidity (norm)', linewidth=1.5, color='darkorange')

# highlight center
center_time = df.loc[idx, 'timestamp']
plt.axvline(center_time, linestyle='--', linewidth=1, color='black', alpha=0.5)

# Highlight a small region
t1 = zoom['timestamp'].iloc[15]
t2 = zoom['timestamp'].iloc[25]
plt.axvspan(t1, t2, color='gray', alpha=0.2, label='Transient Noise Region')

ax2 = plt.twinx()
ax2.plot(zoom['timestamp'], zoom['D2'], linestyle='--', label='D²', color='crimson', linewidth=2)
ax2.set_ylabel('Mahalanobis D²')

plt.title("Failure Case Analysis: Transient Anomaly Suppression")
plt.xlabel("Time")

# combine legends
lines_1, labels_1 = plt.gca().get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
plt.gca().legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

plt.tight_layout()
plt.savefig("figures/fig7_zoom_combined.png", dpi=300)
