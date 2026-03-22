# BEACON: Biophysically Evaluated Anomaly Classification Node
IEEE paper implementation pipeline for event-driven aquatic sensing.

This repository contains the full end-to-end Python pipeline to:
1. Load multivariable water-quality baseline datasets (DO, Turbidity, pH, Temp).
2. Process vectors using adaptive regularized Mahalanobis distance.
3. Establish $\chi^2$ statistical anomaly gating with temporal persistence.
4. Execute biophysically-informed slope validation to isolate true hypoxic/bloom events from baseline noise.
5. Generate publication-ready `.png` diagrams illustrating false-positive suppression and communication frequency reduction.

## Files Included:
- `data.csv`: Normalized baseline data (sample).
- `generate_figures.py`: Pipeline to generate IEEE Figures 3-6 showing normal baseline detection and validations.
- `generate_fig7_combined.py`: Script to generate IEEE Figure 7 demonstrating intelligent suppression of non-biophysical statistical transients.
- `fig*.png`: Resulting plots for integration.

*Created for the BEACON IEEE structural submission.*
