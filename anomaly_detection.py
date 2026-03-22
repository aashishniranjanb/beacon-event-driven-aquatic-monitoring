import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# CONFIGURATION
# ==============================
FEATURES = ['DO', 'pH', 'Temp', 'Turbidity']
SAMPLING_MIN = 15
WINDOW_HOURS = 48
WINDOW_SIZE = int((60 / SAMPLING_MIN) * WINDOW_HOURS)  # 48h window (192 samples)

CHI_THRESHOLD = 18.47
K_PERSIST = 3

DELTA_WINDOW_MIN = 30
DELTA_SAMPLES = int(DELTA_WINDOW_MIN / SAMPLING_MIN)

# Use sigma-relative thresholds for scale invariance
SLOPE_SIGMA_FACTOR = 0.2

COOLDOWN_HOURS = 6
COOLDOWN_SAMPLES = int((60 / SAMPLING_MIN) * COOLDOWN_HOURS)

# ==============================
# VISUAL STYLE (IEEE-like)
# ==============================
plt.rcParams.update({
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'legend.fontsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.linewidth': 0.8,
})

# ==============================
# LOAD REAL DATA
# ==============================

df = pd.read_csv('data.csv')

required_cols = ['time'] + FEATURES
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f'Missing required columns: {missing}')

# enumerate expectation for time key
orig_time_col = 'time'

df[orig_time_col] = pd.to_datetime(df[orig_time_col])
df = df.sort_values(orig_time_col).reset_index(drop=True)

df = df.dropna(subset=FEATURES)

# baseline warning text for paper
print('Evaluation is performed on real baseline data. No labeled HAB events were available; therefore, statistical anomalies are used as proxy rare events.')
print('Because historical NERRS data is constrained to a 15-minute resolution, the burst-sampling slope validation is approximated in simulation using consecutive 15-minute differentials. In physical deployment, this validation stage executes at 1-minute resolution, providing higher-fidelity temporal gating.')

X = df[FEATURES].values

if len(df) < WINDOW_SIZE:
    raise ValueError(f'Data too short: need at least {WINDOW_SIZE} samples (~48 hours at 15-min).')

# ==============================
# MAHALANOBIS DISTANCE (STABLE BASELINE)
# ==============================

def compute_mahalanobis(X, window_size, threshold):
    n, d = X.shape
    D2 = np.full(n, np.nan)

    mu = np.mean(X[:window_size], axis=0)
    cov = np.cov(X[:window_size], rowvar=False)
    cov += 0.01 * np.eye(d)
    inv_cov = np.linalg.inv(cov)

    for i in range(window_size, n):
        # if previous point was benign, refresh baseline; otherwise preserve previous baseline
        if np.isnan(D2[i-1]) or D2[i-1] <= threshold:
            window = X[i-window_size:i]
            mu = np.mean(window, axis=0)
            cov = np.cov(window, rowvar=False)
            cov += 0.01 * np.eye(d)
            try:
                inv_cov = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                # keep previous inverse
                pass

        diff = X[i] - mu
        D2[i] = float(diff.T @ inv_cov @ diff)

    return D2


df['D2'] = compute_mahalanobis(X, WINDOW_SIZE, CHI_THRESHOLD)

df['mahal_flag'] = df['D2'] > CHI_THRESHOLD

# ==============================
# PERSISTENCE FILTER
# ==============================

def apply_persistence(flags, k):
    out = np.zeros(len(flags), dtype=bool)
    for i in range(len(flags)):
        if i < k:
            continue
        if all(flags[i-j] for j in range(k)):
            out[i] = True
    return out


df['persist_flag'] = apply_persistence(df['mahal_flag'].fillna(False).values, K_PERSIST)

# ==============================
# SLOPE VALIDATION (SCALE-INVARIANT)
# ==============================

def slope(series, window):
    return (series - series.shift(window)) / window

std_do = df['DO'].iloc[:WINDOW_SIZE].std()
std_turb = df['Turbidity'].iloc[:WINDOW_SIZE].std()

if std_do == 0 or std_turb == 0:
    raise ValueError('Baseline standard deviation is zero, revise data or baseline window.')


df['dDO'] = slope(df['DO'], DELTA_SAMPLES)
df['dTurb'] = slope(df['Turbidity'], DELTA_SAMPLES)

rel_do_th = SLOPE_SIGMA_FACTOR * std_do
rel_turb_th = SLOPE_SIGMA_FACTOR * std_turb

print(f'Using dynamic slope thresholds: dDO < -{rel_do_th:.4f}; dTurb > {rel_turb_th:.4f}')


df['slope_flag'] = (
    (df['dDO'] < -rel_do_th) &
    (df['dTurb'] > rel_turb_th)
)

# ==============================
# FINAL EVENT DETECTION (WITH COOLDOWN)
# ==============================

events_with_cooldown = np.zeros(len(df), dtype=bool)
cooldown_until = 0

for i in range(len(df)):
    if i < cooldown_until:
        continue
    if df['persist_flag'].iloc[i] and df['slope_flag'].iloc[i]:
        events_with_cooldown[i] = True
        cooldown_until = i + COOLDOWN_SAMPLES


df['event'] = events_with_cooldown

# ==============================
# COMMUNICATION METRICS
# ==============================

total_samples = len(df)
mahal_triggers = df['persist_flag'].sum()
final_events = df['event'].sum()

baseline_tx = total_samples
event_tx = final_events
reduction = 1 - (event_tx / baseline_tx) if baseline_tx > 0 else np.nan

print('Total Samples:', total_samples)
print('Mahalanobis triggers (after persistence):', mahal_triggers)
print('Final events (after slope + cooldown):', final_events)
print('Transmission Reduction: {:.2f}%'.format(reduction * 100))

# ==============================
# PLOTTING (IEEE STYLE)
# ==============================

df['DO_norm'] = (df['DO'] - df['DO'].mean()) / df['DO'].std()
df['Turb_norm'] = (df['Turbidity'] - df['Turbidity'].mean()) / df['Turbidity'].std()

# FIGURE 1: Mahalanobis
plt.figure(figsize=(10, 3.2))
plt.plot(df[orig_time_col], df['D2'], color='#1f77b4', linewidth=0.9, label=r'$D^2$')
plt.axhline(CHI_THRESHOLD, color='#ff7f0e', linestyle='--', linewidth=1.2, label=r'$\chi^2$ Threshold')
plt.axhline(20, color='gray', linestyle=':', linewidth=1.0, label='20')
plt.axhline(22.5, color='black', linestyle='-.', linewidth=1.0, label='22.5')
plt.scatter(df.loc[df['persist_flag'], orig_time_col], df.loc[df['persist_flag'], 'D2'], s=10, c='red', label='Persisted anomaly')
plt.title('FIGURE 1 - Mahalanobis Detection')
plt.xlabel('Time')
plt.ylabel(r'$D^2$')
plt.ylim(0, 25)  # to include up to 22.5
plt.legend(frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.1), loc='lower center')  # legend higher above
plt.grid(True, alpha=0.3, linewidth=0.3)
plt.tight_layout()
plt.savefig('fig1_mahalanobis.png', dpi=300)

# FIGURE 2: Slope Validation
plt.figure(figsize=(10, 3.2))
plt.plot(df[orig_time_col], df['DO_norm'], color='#1f77b4', linewidth=0.9, label='DO (normalized)')
plt.plot(df[orig_time_col], df['Turb_norm'], color='#2ca02c', linewidth=0.9, label='Turbidity (normalized)')
plt.scatter(df.loc[df['event'], orig_time_col], df.loc[df['event'], 'DO_norm'], s=20, c='black', label='Final event')
plt.title('FIGURE 2 - Slope Validation')
plt.xlabel('Time')
plt.ylabel('Normalized values')
plt.ylim(-6, 6)  # include 4,5,6
plt.yticks(list(plt.yticks()[0]) + [4, 5, 6])  # add ticks at 4,5,6
plt.legend(frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.1), loc='lower center')  # legend higher above
plt.grid(True, alpha=0.3, linewidth=0.3)
plt.tight_layout()
plt.savefig('fig2_slope.png', dpi=300)

# FIGURE 3: Final Events Timeline
plt.figure(figsize=(10, 3.2))
plt.plot(df[orig_time_col], df['DO'], color='#1f77b4', linewidth=0.9, label='DO')
plt.scatter(df.loc[df['event'], orig_time_col], df.loc[df['event'], 'DO'], s=20, c='red', label='Final event')
plt.title('FIGURE 3 - Final Event Timeline')
plt.xlabel('Time')
plt.ylabel('Dissolved Oxygen (mg/L)')
plt.legend(frameon=False, ncol=2, loc='upper right')
plt.grid(True, alpha=0.3, linewidth=0.3)
plt.tight_layout()
plt.savefig('fig3_events.png', dpi=300)

plt.show()
