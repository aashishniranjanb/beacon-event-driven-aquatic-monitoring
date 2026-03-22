# 🌊 BECON: Biophysically Evaluated Anomaly Classification Node

[![IEEE - Ready](https://img.shields.io/badge/IEEE-Ready-blue.svg)](https://ieee.org)
[![License - MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python - 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)

**BECON** is an ultra-low-power, event-driven anomaly detection framework designed for real-time aquatic monitoring. By combining multivariate statistical boundaries with biophysically-informed temporal constraints, BECON achieves high detection sensitivity while reducing communication telemetry by over **99%**.

---

## 🏗️ System Architecture

![System Architecture](figures/fig1_architecture.png)

The BEACON node integrates multi-parameter sensing (DO, Turbidity, pH, Temperature) into a hierarchical decision pipeline:
1. **Adaptive Normalization**: Standardizes raw sensor data using rolling statistical windows.
2. **Mahalanobis statistical Gating**: Detects multivariate deviations using a regularized covariance model.
3. **$\chi^2$ Thresholding & Persistence**: Filters transient sensor noise through statistical probability gates.
4. **Biophysical Validation**: Enforces ecological consistency (e.g., the inverse relationship between DO and Turbidity during bloom/hypoxic events).

---

## 🚀 Key Features

- **Multivariate Intelligence**: Leverages the Mahalanobis distance to capture complex inter-parameter correlations.
- **Energy-Efficient by Design**: Communication hardware only activates upon validated event detection.
- **Noise Robustness**: Dual-stage filtering rejects sensor jitter and environmental fluctuations that trigger standard threshold-based systems.
- **Real-World Validated**: Tested against NERRS environmental datasets with injected hypoxic stressors.

---

## 📊 Performance at a Glance

| Metric | Traditional Periodic | BECON (Proposed) |
| :--- | :--- | :--- |
| **Transmissions / Day** | 96 (at 15-min intervals) | **< 1** (Normal Conditions) |
| **Power Savings** | Baseline | **~99.17% reduction** |
| **False Alarms** | High (Threshold-based) | **Minimal** (Biophysical-Gated) |

---

## 📁 Repository Structure

```text
.
├── generate_figures.py        # Main pipeline: Figures 3, 4, 5, 6
├── generate_fig7_combined.py # Intelligence Demo: Transient Suppression (Fig 7)
├── data.csv                  # Baseline NERRS-style dataset
├── README.md                 # Project documentation
└── [figures]                 # Generated IEEE publication assets
```

---

## 🛠️ Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/aashishniranjanb/BECON.git
   cd BECON
   ```

2. **Install dependencies**:
   ```bash
   pip install numpy pandas matplotlib scipy
   ```

3. **Run the pipeline**:
   ```bash
   # Generate standard IEEE results
   python generate_figures.py

   # Generate the False-Positive Suppression Case Study
   python generate_fig7_combined.py
   ```

---

## 📖 Citation

If you use this work in your research, please cite our IEEE paper:

```latex
@proceedings{becon2026,
  title={BEACON: A Biophysically Evaluated Anomaly Classification Node for Ultra-Low-Power Aquatic Monitoring},
  author={Aashish Niranjan B.},
  year={2026},
  organization={IEEE}
}
```

---

## 👋 Acknowledgments
Evaluation data provided by the **National Estuarine Research Reserve System (NERRS)**. Developed for researchers in aquaculture and environmental informatics.
