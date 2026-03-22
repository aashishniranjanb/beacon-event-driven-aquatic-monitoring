import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
import config

def load_and_preprocess():
    print(f"Loading data from {config.DATA_PATH}...")
    df = pd.read_csv(config.DATA_PATH, parse_dates=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    df = df.rename(columns={"time": "timestamp", "Turbidity": "Turb"})
    df = df.dropna(subset=config.FEATURES).reset_index(drop=True)
    return df

def inject_anomaly(df):
    print("Injecting controlled hypoxic anomaly...")
    n_samples = len(df)
    anomaly_start = int(n_samples * 0.7)
    anomaly_len = 16 

    for i in range(anomaly_len):
        idx = anomaly_start + i
        df.loc[idx, "DO"] -= 1.5 * i      
        df.loc[idx, "Turb"] += 2.0 * i     

    for i in range(anomaly_len, anomaly_len + 20):
        idx = anomaly_start + i
        df.loc[idx, "DO"] -= 1.5 * (anomaly_len - 1)
        df.loc[idx, "Turb"] += 2.0 * (anomaly_len - 1)
    
    return df, anomaly_start, anomaly_len

def run_mahalanobis(df):
    print("Computing Mahalanobis distance...")
    rolling_mean = df[config.FEATURES].rolling(config.WINDOW, min_periods=config.WINDOW).mean()
    rolling_std  = df[config.FEATURES].rolling(config.WINDOW, min_periods=config.WINDOW).std()
    Z = (df[config.FEATURES] - rolling_mean) / (rolling_std + 1e-6)

    D2 = np.full(len(df), np.nan)
    for i in range(config.WINDOW, len(df)):
        window_data = Z.iloc[i-config.WINDOW:i].dropna()
        if len(window_data) < config.WINDOW: continue
        mu = window_data.mean().values
        cov = np.cov(window_data.values.T)
        cov_reg = cov + config.LAMBDA * np.eye(len(config.FEATURES))
        try:
            inv_cov = np.linalg.inv(cov_reg)
        except: continue
        x = Z.iloc[i].values
        if np.any(np.isnan(x)): continue
        diff = x - mu
        D2[i] = diff.T @ inv_cov @ diff
    
    df["D2"] = D2
    return df

def run_detection(df):
    print("Running χ² gating and persistence filtering...")
    df["anomaly_raw"] = df["D2"] > config.CHI_THRESH
    df["anomaly_persist"] = (df["anomaly_raw"].rolling(config.K).sum() == config.K).astype(int).fillna(0)

    print("Running biophysically-informed slope validation...")
    df["DO_slope"] = df["DO"].diff().rolling(config.SLOPE_WINDOW).mean()
    df["Turb_slope"] = df["Turb"].diff().rolling(config.SLOPE_WINDOW).mean()

    df["slope_valid"] = (
        (df["DO_slope"] < config.DO_DROP_THRESH) &
        (df["Turb_slope"] > config.TURB_RISE_THRESH)
    )

    df["final_event"] = (df["anomaly_persist"] == 1) & (df["slope_valid"] == True)
    return df

def generate_publication_figures(df, anomaly_start, anomaly_len):
    print(f"Generating assets into {config.FIGURES_PATH}...")
    plt.rcParams.update(config.IEEE_STYLE)
    
    # FIG 3: MAHALANOBIS
    plt.figure(figsize=(10,4))
    plt.plot(df["timestamp"], df["D2"], linewidth=1, color='blue', alpha=0.7)
    plt.axhline(config.CHI_THRESH, linestyle="--", color='red', label=r"$\chi^2$ Threshold")
    plt.scatter(df["timestamp"][df["anomaly_persist"]==1], df["D2"][df["anomaly_persist"]==1], s=20, color='red', label="Persistent")
    plt.title("Statistical Gating: Mahalanobis Distance")
    plt.xlabel("Time")
    plt.ylabel("$D^2$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_PATH}fig3_mahal.png")

    # FIG 4: SLOPE
    plt.figure(figsize=(10,4))
    DO_norm = (df["DO"] - df["DO"].mean()) / df["DO"].std()
    Turb_norm = (df["Turb"] - df["Turb"].mean()) / df["Turb"].std()
    plt.plot(df["timestamp"], DO_norm, linewidth=1, label="Normalized DO", color='royalblue')
    plt.plot(df["timestamp"], Turb_norm, linewidth=1, label="Normalized Turb", color='orange')
    plt.scatter(df["timestamp"][df["slope_valid"]], DO_norm[df["slope_valid"]], s=30, color='red', label="Slope Validated")
    plt.title("Temporal Slope Validation (Biophysical Signature)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_PATH}fig4_slope.png")

    # FIG 5: EVENTS
    plt.figure(figsize=(10,4))
    plt.plot(df["timestamp"], df["DO"], linewidth=1, color='teal', label="DO Signal")
    plt.scatter(df["timestamp"][df["final_event"]], df["DO"][df["final_event"]], s=50, color='red', label="Final Event")
    plt.title("Final Corrected Event Timeline")
    plt.xlabel("Time")
    plt.ylabel("DO (mg/L)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_PATH}fig5_events.png")

    # FIG 6: COMMUNICATION
    periodic_tx = 48 
    days = max(1, (df["timestamp"].max() - df["timestamp"].min()).days)
    proposed_tx = df["final_event"].sum() / days
    plt.figure(figsize=(5,4))
    plt.bar(["Periodic", "Event-Driven"], [periodic_tx, proposed_tx], color=['gray', 'green'])
    plt.title("Communication Reduction Efficiency")
    plt.ylabel("Transmissions / Day")
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_PATH}fig6_comm.png")

    # FIG 7: INTEL ZOOM
    zoom_start = max(0, anomaly_start - 24)
    zoom_end = min(len(df), anomaly_start + 48)
    plt.figure(figsize=(10,4))
    fig, ax1 = plt.subplots(figsize=(10,4))
    ax2 = ax1.twinx()
    ax1.plot(df.loc[zoom_start:zoom_end, "timestamp"], df.loc[zoom_start:zoom_end, "DO"], 'b-', label="DO")
    ax2.plot(df.loc[zoom_start:zoom_end, "timestamp"], df.loc[zoom_start:zoom_end, "Turb"], 'r-', label="Turb")
    t_start = df.loc[anomaly_start, "timestamp"]
    t_end = df.loc[anomaly_start+anomaly_len-1, "timestamp"]
    ax1.axvspan(t_start, t_end, color='gray', alpha=0.2, label="Anomaly Window")
    ax1.set_xlabel('Time')
    ax1.set_ylabel('DO (mg/L)', color='b')
    ax2.set_ylabel('Turbidity (NTU)', color='r')
    plt.title("Biophysical Event Signature (Magnified View)")
    plt.tight_layout()
    plt.savefig(f"{config.FIGURES_PATH}fig7_zoom.png")

def save_summary(df):
    periodic_tx = 48
    days = max(1, (df["timestamp"].max() - df["timestamp"].min()).days)
    proposed_tx = df["final_event"].sum() / days
    reduction = (1 - proposed_tx/periodic_tx)*100
    
    with open(config.RESULTS_PATH, "w") as f:
        f.write("BEACON PIPELINE EXECUTION SUMMARY\n")
        f.write("==================================\n")
        f.write(f"Total anomalies (raw): {df['anomaly_raw'].sum()}\n")
        f.write(f"After persistence filtering: {df['anomaly_persist'].sum()}\n")
        f.write(f"Final validated events: {df['final_event'].sum()}\n")
        f.write(f"Periodic Transmissions / Day: {periodic_tx}\n")
        f.write(f"Event-Driven Transmissions / Day: {proposed_tx:.2f}\n")
        f.write(f"Total Transmission Reduction: {reduction:.2f}%\n")
    
    print(f"Summary written to {config.RESULTS_PATH}")

if __name__ == "__main__":
    df = load_and_preprocess()
    df, a_start, a_len = inject_anomaly(df)
    df = run_mahalanobis(df)
    df = run_detection(df)
    generate_publication_figures(df, a_start, a_len)
    save_summary(df)
    print("Pipeline execution complete.")
