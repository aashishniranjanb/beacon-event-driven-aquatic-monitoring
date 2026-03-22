import numpy as np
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

# Load multi-site data
df_all = pd.read_csv("multi_site_data.csv")
df_all['time'] = pd.to_datetime(df_all['time'])

# For simplicity, assume we run the anomaly detection per site
# Here, we'll simulate D2 computation for each site

WINDOW_SIZE = 192
CHI_THRESHOLD = 18.47

def compute_d2_for_site(df_site):
    features = ['DO', 'pH', 'Temp', 'Turbidity']
    X = df_site[features].values
    
    means = []
    covs = []
    
    for i in range(len(X)):
        if i < WINDOW_SIZE:
            means.append(None)
            covs.append(None)
            continue
        
        window = X[i-WINDOW_SIZE:i]
        
        mu = np.mean(window, axis=0)
        cov = np.cov(window, rowvar=False)
        cov += 0.01 * np.eye(len(features))
        
        means.append(mu)
        covs.append(cov)
    
    D2 = []
    for i in range(len(X)):
        if means[i] is None:
            D2.append(np.nan)
            continue
        
        diff = X[i] - means[i]
        inv_cov = np.linalg.inv(covs[i])
        d2 = diff.T @ inv_cov @ diff
        D2.append(d2)
    
    df_site = df_site.copy()
    df_site['D2'] = D2
    return df_site

# Compute D2 for each site
sites = df_all['site'].unique()
site_dfs = []
for site in sites:
    df_site = df_all[df_all['site'] == site].reset_index(drop=True)
    df_site = compute_d2_for_site(df_site)
    site_dfs.append(df_site)

df_all_with_d2 = pd.concat(site_dfs)

# Plot
fig, axes = plt.subplots(len(sites), 1, figsize=(6,4), sharex=True)

for i, site in enumerate(sites):
    data = df_all_with_d2[df_all_with_d2['site'] == site]
    
    axes[i].plot(data['time'], data['D2'], linewidth=1, color='#1f77b4')
    axes[i].axhline(CHI_THRESHOLD, linestyle='--', linewidth=1, color='#aec7e8')
    axes[i].set_title(site, fontsize=9)
    axes[i].set_ylabel("D²")
    axes[i].grid(True, linestyle='--', linewidth=0.2, alpha=0.5)

plt.xticks(rotation=30)
plt.xlabel("Time")
plt.tight_layout()
plt.savefig("fig4_multi_site.png", dpi=300)