import numpy as np
import pandas as pd

# -----------------------------
# CONFIG
# -----------------------------
NUM_SITES = 3
DAYS = 10
INTERVAL_MIN = 15

SAMPLES = int((24*60/INTERVAL_MIN) * DAYS)

# -----------------------------
# BASE GENERATOR
# -----------------------------
def generate_site(site_id):
    time = pd.date_range(start="2023-01-01", periods=SAMPLES, freq=f"{INTERVAL_MIN}min")
    
    # Different baseline per site
    base_DO = np.random.uniform(5, 8)
    base_temp = np.random.uniform(24, 30)
    base_ph = np.random.uniform(7.5, 8.5)
    base_turb = np.random.uniform(5, 20)
    
    data = []
    
    for i, t in enumerate(time):
        # Daily cycle (sin wave)
        day_cycle = np.sin(2 * np.pi * (i % 96) / 96)
        
        DO = base_DO + 0.5 * day_cycle + np.random.normal(0, 0.1)
        Temp = base_temp + 2 * day_cycle + np.random.normal(0, 0.2)
        pH = base_ph + 0.1 * day_cycle + np.random.normal(0, 0.05)
        Turb = base_turb + np.random.normal(0, 0.5)
        
        data.append([t, DO, pH, Temp, Turb])
    
    df = pd.DataFrame(data, columns=["time","DO","pH","Temp","Turbidity"])
    df["site"] = f"Site_{site_id}"
    
    return df

# -----------------------------
# HAB INJECTION
# -----------------------------
def inject_hab(df, start=300, duration=60):
    df = df.copy()
    
    for i in range(start, start + duration):
        if i >= len(df):
            break
        
        df.loc[i, 'DO'] -= 0.05 * (i - start)
        df.loc[i, 'Turbidity'] += 0.1 * (i - start)
    
    return df

# -----------------------------
# GENERATE ALL SITES
# -----------------------------
all_sites = []

for s in range(NUM_SITES):
    df_site = generate_site(s)
    
    # Inject event only in one site (for realism)
    if s == 1:
        df_site = inject_hab(df_site)
    
    all_sites.append(df_site)

df_all = pd.concat(all_sites)
df_all.to_csv("multi_site_data.csv", index=False)

print("Generated multi-site dataset!")