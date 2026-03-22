import pandas as pd
import matplotlib.pyplot as plt

# Global IEEE style
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
})

# Load data
df = pd.read_csv("data.csv")
df['time'] = pd.to_datetime(df['time'])

start, end = 500, 550  # around the injected event
zoom = df.iloc[start:end]

plt.figure(figsize=(6,3))

plt.plot(zoom['time'], zoom['DO'], color='#1f77b4', linewidth=1.5, label="DO")
plt.plot(zoom['time'], zoom['Turbidity'], color='#ff7f0e', linewidth=1.5, label="Turbidity")

# Highlight event window
t1 = zoom['time'].iloc[10]
t2 = zoom['time'].iloc[30]
plt.axvspan(t1, t2, color='#d3d3d3', alpha=0.3)

# Arrow annotation
plt.annotate("DO ↓",
             xy=(t1, zoom['DO'].iloc[10]),
             xytext=(t1, zoom['DO'].iloc[10]+1),
             arrowprops=dict(arrowstyle="->", color='black'))

plt.annotate("Turbidity ↑",
             xy=(t2, zoom['Turbidity'].iloc[30]),
             xytext=(t2, zoom['Turbidity'].iloc[30]+2),
             arrowprops=dict(arrowstyle="->", color='black'))

plt.xlabel("Time")
plt.ylabel("Value")
plt.title("Event Window Showing Biophysical Signature")

plt.legend(frameon=False)
plt.grid(True, linestyle='--', linewidth=0.2, alpha=0.5)
plt.tight_layout()
plt.savefig("fig5_event_zoom.png", dpi=300)