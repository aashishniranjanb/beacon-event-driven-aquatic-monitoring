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

fig, ax = plt.subplots(figsize=(8, 4))
ax.axis('off')

# Define the pipeline steps and their descriptions
pipeline = [
    ("Raw Data", "DO, Turb, pH, Temp"),
    ("Normalization", "Rolling Z-Score"),
    ("Feature Vector", "[$z_1, z_2, z_3, z_4$]"),
    ("Mahalanobis", "Statistical Gating"),
    ("Biophysical", "Slope Validation"),
    ("Event Trigger", "Telemetry")
]

x_positions = [0, 1.5, 3, 4.5, 6, 7.5]

for i, (step, desc) in enumerate(pipeline):
    # Draw box
    rect = plt.Rectangle((x_positions[i]-0.6, 0.4), 1.2, 0.6, 
                         facecolor='#e1f5fe', edgecolor='#01579b', linewidth=1)
    ax.add_patch(rect)
    
    # Add text
    ax.text(x_positions[i], 0.8, step, ha='center', va='center', fontweight='bold', color='#01579b')
    ax.text(x_positions[i], 0.6, desc, ha='center', va='center', fontsize=7, color='#0277bd')
    
    # Add arrow
    if i < len(pipeline) - 1:
        ax.annotate("", xy=(x_positions[i+1]-0.6, 0.7), xytext=(x_positions[i]+0.6, 0.7),
                    arrowprops=dict(arrowstyle="->", color='#01579b', linewidth=1))

ax.set_xlim(-1, 8.5)
ax.set_ylim(0, 1.5)
ax.set_title("BEACON Data Processing Pipeline", pad=20)

plt.tight_layout()
plt.savefig("figures/fig2_pipeline.png", dpi=300)
print("Generated figures/fig2_pipeline.png")
