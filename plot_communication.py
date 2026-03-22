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

labels = ["Periodic", "Proposed"]
values = [96, 2]

plt.figure(figsize=(4,3))

bars = plt.bar(labels, values, color=['#aec7e8', '#1f77b4'])

for i, v in enumerate(values):
    plt.text(i, v + 2, str(v), ha='center', fontsize=8)

plt.ylabel("Transmissions/day")
plt.title("Communication Reduction")

plt.grid(axis='y', linestyle='--', linewidth=0.2, alpha=0.5)
plt.tight_layout()
plt.savefig("fig6_communication.png", dpi=300)