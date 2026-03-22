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

fig, ax = plt.subplots(figsize=(8, 6))
ax.axis('off')

# Define the steps
steps = [
    "Sensors",
    "Normalization",
    "Mahalanobis\n(χ² Gate)",
    "Persistence\n(k=3)",
    "Burst Sampling",
    "Slope Validation",
    "Transmission +\nCooldown"
]

y_positions = [6, 5, 4, 3, 2, 1, 0]

# Draw boxes and arrows
for i, step in enumerate(steps):
    ax.text(0.5, y_positions[i], step, ha='center', va='center', 
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1f77b4", edgecolor="black"))
    if i < len(steps) - 1:
        ax.arrow(0.5, y_positions[i] - 0.3, 0, -0.4, head_width=0.05, head_length=0.1, fc='black', ec='black')

ax.set_xlim(0, 1)
ax.set_ylim(-0.5, 6.5)
ax.set_title("BEACON Architecture: Dual-Stage Event-Driven Pipeline")

plt.tight_layout()
plt.savefig("figures/fig1_architecture.png", dpi=300)