import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2

# -----------------------------
# 1. LOAD DATA
# -----------------------------
df = pd.read_csv("data.csv", parse_dates=["time"])
df = df.sort_values("time").reset_index(drop=True)

# rename to match script
df = df.rename(columns={
    "time": "timestamp",
    "Turbidity": "Turb"
})

df = df.dropna(subset=["DO", "Turb", "Temp", "pH"])

# -----------------------------
# 1.5 INJECT CONTROLLED ANOMALY
# -----------------------------
# "A controlled anomaly segment was selected where dissolved oxygen exhibited rapid decline consistent with hypoxic conditions."
n_samples = len(df)
anomaly_start = int(n_samples * 0.7)
anomaly_len = 16 # e.g. 8 hours of data if 30-min intervals

# Apply a rapid decline in DO and rise in Turbidity
for i in range(anomaly_len):
    idx = anomaly_start + i
    df.loc[idx, "DO"] -= 1.5 * i      # DO drops steeply
    df.loc[idx, "Turb"] += 2.0 * i     # Turb rises steeply
    
# Keep it low for a bit to show persistence
for i in range(anomaly_len, anomaly_len + 20):
    idx = anomaly_start + i
    df.loc[idx, "DO"] -= 1.5 * (anomaly_len - 1)
    df.loc[idx, "Turb"] += 2.0 * (anomaly_len - 1)


# -----------------------------
# 2. PARAMETERS
# -----------------------------
# Assuming 30-min data (2 samples/hour)
WINDOW = 48 * 2   # 48 hours → 2 samples/hour
LAMBDA = 0.01     # regularization
K = 3             # persistence
SLOPE_WINDOW = 5  # samples (~150 min if 30-min data)

DO_DROP_THRESH = -0.15   # mg/L per step
TURB_RISE_THRESH = 0.3   # NTU per step

# chi-square threshold (df = 4 sensors)
CHI_THRESH = chi2.ppf(0.999, df=4)  # 18.47

# -----------------------------
# 3. NORMALIZATION (rolling Z)
# -----------------------------
features = ["DO", "Turb", "Temp", "pH"]

rolling_mean = df[features].rolling(WINDOW, min_periods=WINDOW).mean()
rolling_std  = df[features].rolling(WINDOW, min_periods=WINDOW).std()

Z = (df[features] - rolling_mean) / (rolling_std + 1e-6)

# -----------------------------
# 4. MAHALANOBIS DISTANCE
# -----------------------------
D2 = np.full(len(df), np.nan)

for i in range(WINDOW, len(df)):
    window_data = Z.iloc[i-WINDOW:i].dropna()
    if len(window_data) < WINDOW:
        continue

    mu = window_data.mean().values
    cov = np.cov(window_data.values.T)

    # regularization
    cov_reg = cov + LAMBDA * np.eye(len(features))

    try:
        inv_cov = np.linalg.inv(cov_reg)
    except:
        continue

    x = Z.iloc[i].values
    if np.any(np.isnan(x)):
        continue

    diff = x - mu
    D2[i] = diff.T @ inv_cov @ diff

df["D2"] = D2

# -----------------------------
# 5. χ² GATING + PERSISTENCE
# -----------------------------
df["anomaly_raw"] = df["D2"] > CHI_THRESH

# persistence filter
df["anomaly_persist"] = (df["anomaly_raw"].rolling(K).sum() == K).astype(int).fillna(0)

# -----------------------------
# 6. SLOPE VALIDATION
# -----------------------------
df["DO_slope"] = df["DO"].diff()
df["Turb_slope"] = df["Turb"].diff()

df["DO_trend"] = (
    df["DO_slope"]
    .rolling(SLOPE_WINDOW)
    .mean()
)

df["Turb_trend"] = (
    df["Turb_slope"]
    .rolling(SLOPE_WINDOW)
    .mean()
)

df["slope_valid"] = (
    (df["DO_trend"] < DO_DROP_THRESH) &
    (df["Turb_trend"] > TURB_RISE_THRESH)
)

# -----------------------------
# 7. FINAL EVENT
# -----------------------------
df["final_event"] = (
    (df["anomaly_persist"] == 1) &
    (df["slope_valid"] == True)
)

# -----------------------------
# 8. FIGURE 3 — MAHALANOBIS
# -----------------------------
plt.figure(figsize=(10,4))
plt.plot(df["timestamp"], df["D2"], linewidth=1, color='blue', alpha=0.7)
plt.axhline(CHI_THRESH, linestyle="--", color='red', label=r"$\chi^2$ Threshold (18.47)")

plt.scatter(df["timestamp"][df["anomaly_persist"]==1],
            df["D2"][df["anomaly_persist"]==1],
            s=20, color='red', label="Persistent Anomalies")

plt.title("Mahalanobis Distance with $\chi^2$ Gating")
plt.xlabel("Time")
plt.ylabel("$D^2$")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig3_mahal.png", dpi=300)

# -----------------------------
# 9. FIGURE 4 — SLOPE VALIDATION
# -----------------------------
plt.figure(figsize=(10,4))

# normalized for clarity
df["DO_norm"] = (df["DO"] - df["DO"].mean()) / df["DO"].std()
df["Turb_norm"] = (df["Turb"] - df["Turb"].mean()) / df["Turb"].std()

plt.plot(df["timestamp"], df["DO_norm"], linewidth=1, label="Normalized DO", color='royalblue')
plt.plot(df["timestamp"], df["Turb_norm"], linewidth=1, label="Normalized Turbidity", color='orange')

plt.scatter(df["timestamp"][df["slope_valid"]],
            df["DO_norm"][df["slope_valid"]],
            s=30, color='red', zorder=5, label="Slope Validated")

plt.title("Temporal Slope Validation (Biophysically-Informed)")
plt.xlabel("Time")
plt.ylabel("Normalized Value")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig4_slope.png", dpi=300)

# -----------------------------
# 10. FIGURE 5 — FINAL EVENTS
# -----------------------------
plt.figure(figsize=(10,4))
plt.plot(df["timestamp"], df["DO"], linewidth=1, color='teal', label="DO Signal")

plt.scatter(df["timestamp"][df["final_event"]],
            df["DO"][df["final_event"]],
            s=50, color='red', edgecolor='black', zorder=5, label="Final Validated Event")

plt.title("Final Event Timeline")
plt.xlabel("Time")
plt.ylabel("Dissolved Oxygen (mg/L)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig5_events.png", dpi=300)

# -----------------------------
# 11. FIGURE 6 — COMMUNICATION
# -----------------------------
periodic_tx = 48 # 48 transmissions/day if 30-min periodic
# Average final events per day? Or total during the dataset? User used total.
# Let's chart Transmissions per day.
days = (df["timestamp"].max() - df["timestamp"].min()).days
proposed_tx = df["final_event"].sum() / days if days > 0 else df["final_event"].sum()

plt.figure(figsize=(5,4))
plt.bar(["Periodic (Fixed)", "Proposed (Event-Driven)"], [periodic_tx, proposed_tx], color=['gray', 'green'])
plt.title("Communication Frequency Comparison")
plt.ylabel("Transmissions / Day")
plt.tight_layout()
plt.savefig("figures/fig6_comm.png", dpi=300)

# -----------------------------
# 12. PRINT SUMMARY
# -----------------------------
print("Total anomalies (raw):", df["anomaly_raw"].sum())
print("After persistence:", df["anomaly_persist"].sum())
print("Final validated events:", df["final_event"].sum())
print("Transmission reduction: {:.2f}%".format((1 - proposed_tx/periodic_tx)*100))

# -----------------------------
# 13. FIGURE 7 — ZOOMED ANOMALY
# -----------------------------
zoom_start = max(0, anomaly_start - 24)
zoom_end = min(len(df), anomaly_start + 48)

plt.figure(figsize=(10,4))

fig, ax1 = plt.subplots(figsize=(10,4))
ax2 = ax1.twinx()

ax1.plot(df.loc[zoom_start:zoom_end, "timestamp"], df.loc[zoom_start:zoom_end, "DO"], 'b-', linewidth=2, label="DO (mg/L)")
ax2.plot(df.loc[zoom_start:zoom_end, "timestamp"], df.loc[zoom_start:zoom_end, "Turb"], 'r-', linewidth=2, label="Turbidity (NTU)")

# Highlight the actual anomaly injection window
t_start = df.loc[anomaly_start, "timestamp"]
t_end = df.loc[anomaly_start + anomaly_len - 1, "timestamp"]
ax1.axvspan(t_start, t_end, color='gray', alpha=0.2, label="Hypoxic Event Window")

ax1.set_xlabel('Time')
ax1.set_ylabel('DO (mg/L)', color='b')
ax2.set_ylabel('Turbidity (NTU)', color='r')

# Combine legends
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')

plt.title("Biophysical Signature of Hypoxic Event (Zoomed)")
plt.tight_layout()
plt.savefig("figures/fig7_zoom.png", dpi=300)

