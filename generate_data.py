import pandas as pd
import numpy as np

# Generate synthetic data
n = 1000
start_time = pd.Timestamp('2023-01-01 00:00:00')
times = [start_time + pd.Timedelta(minutes=15*i) for i in range(n)]

# Base values with some noise
DO = 7 + 0.5 * np.sin(np.linspace(0, 4*np.pi, n)) + np.random.normal(0, 0.1, n)
pH = 7.5 + 0.2 * np.random.normal(0, 1, n)
Temp = 25 + 2 * np.sin(np.linspace(0, 2*np.pi, n)) + np.random.normal(0, 0.5, n)
Turbidity = 10 + 2 * np.random.normal(0, 1, n)

# Ensure positive
DO = np.clip(DO, 0, 10)
pH = np.clip(pH, 6, 9)
Temp = np.clip(Temp, 15, 35)
Turbidity = np.clip(Turbidity, 0, 20)

df = pd.DataFrame({
    'time': times,
    'DO': DO,
    'pH': pH,
    'Temp': Temp,
    'Turbidity': Turbidity
})

df.to_csv('data.csv', index=False)
print("data.csv generated with", n, "rows.")