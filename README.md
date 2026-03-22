# 🌊 BEACON: Event-Driven Aquatic Monitoring

<div align="center">

[![IEEE - Research](https://img.shields.io/badge/IEEE-Paper-blue.svg)](paper/main.tex)
[![License - MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python - 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Status - Production](https://img.shields.io/badge/Status-Production--Ready-red.svg)](https://github.com/aashishniranjanb/beacon-event-driven-aquatic-monitoring)

**Integrated Multivariate Anomaly Detection and Biophysically-Informed Validation for Ultra-Low-Power IoT.**

</div>

---

## 🏗️ System Architecture

![System Architecture](figures/fig1_architecture.png)

BEACON (Biophysically Evaluated Anomaly Classification Node) is designed to solve the **Baseline Fatigue** challenge in aquatic environmental monitoring. By combining covariance-aware statistical modeling with real-world ecological constraints, BEACON identifies meaningful events (e.g., Algal Blooms, Hypoxia) while reducing communication energy by over **99%**.

### 🛠️ The Dual-Stage Pipeline
1.  **Statistical Gating**: Computes the **Regularized Mahalanobis Distance** to detect multivariate deviations from a learned baseline.
2.  **Biophysical Validation**: Enforces **Temporal Slope Constraints** (e.g., the inverse relationship between DO and Turbidity) to reject transient statistical noise.

---

## 🚀 Key Features

- **99.17% Efficiency**: Reduces daily transmissions from 96 to near-zero under normal conditions.
- **Hardware-Aware**: Optimized for low-memory, low-power MCUs (Edge Computing).
- **Domain-Integrated**: Validates anomalies against real-world biophysical trends, minimizing false positives.
- **Modular Design**: Separated configuration, source, and data layers for research reproducibility.

---

## 📊 Performance Benchmark

| Monitoring Method | Power Consumption | Data Fidelity | False Positives |
| :--- | :---: | :---: | :---: |
| **Periodic Telemetry** | High (Continuous) | Redundant | High |
| **Simple Thresholding** | Low | Variable | High |
| **BEACON (Ours)** | **Ultra-Low** | **Event-Specific** | **Minimal** |

---

## 📁 Repository Structure

```text
beacon-aqua-sense/
├── src/                    # Core Detection Logic
│   ├── pipeline.py         # Main Execution Entry
│   └── config.py           # Thresholds & Parameters
├── data/                   # Environmental Datasets
├── paper/                  # IEEE LaTeX Source
├── figures/                # Publication-Ready Visuals
├── results/                # Execution Summaries
└── requirements.txt        # Dependency Management
```

---

## 🛠️ Usage Guide

### **1. Setup Environment**
```bash
# Clone the repository
git clone https://github.com/aashishniranjanb/beacon-event-driven-aquatic-monitoring.git
cd beacon-event-driven-aquatic-monitoring

# Install dependencies
pip install -r requirements.txt
```

### **2. Run Analysis**
```bash
# Execute the full pipeline (Detection + Plotting)
python src/pipeline.py
```

### **3. Review Outcomes**
Check the `figures/` directory for IEEE assets and `results/output_summary.txt` for the final transmission reduction statistics.

---

## 📖 Citation

```latex
@proceedings{becon2026,
  title={BEACON: A Biophysically Evaluated Anomaly Classification Node for Ultra-Low-Power Aquatic Monitoring},
  author={Aashish Niranjan B.},
  year={2026},
  organization={IEEE}
}
```

---

## 👋 Contacts & Contributions
Created by **Aashish Niranjan B.** for the BEACON Architecture project.
For researchers in **Internet of Ocean Things (IoOT)** and **Aquaculture Informatics**.
