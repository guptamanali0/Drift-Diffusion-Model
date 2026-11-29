# Modeling Evidence Accumulation in Decision-Making using the Drift Diffusion Model (DDM)

**Author:** Manali Gupta (Roll No: 2025204024)  
**Course:** Introduction to Neural and Cognitive Modelling (INCM) — M.Tech CSE, IIIT Hyderabad  

## Overview
This repository contains the complete, reproducible computational pipeline for modeling two-alternative forced-choice (2AFC) visual decision-making using the **Drift Diffusion Model (DDM)** and benchmarking it against the **Linear Ballistic Accumulator (LBA)** and a contrast-invariant **Null Baseline** on an IBL-protocol behavioral dataset (6 visual contrast levels: `0%`, `6.25%`, `12.5%`, `25%`, `50%`, `100%`).

### Key Results
| Model | Free Params ($k$) | NLL | AIC | BIC | $\Delta$AIC vs. DDM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Standard DDM** | 8 | 878.50 | **1772.99** | **1826.59** | **0.00** |
| Simplified LBA | 10 | 1056.92 | 2133.84 | 2200.83 | +360.84 |
| Null Baseline | 3 | 1778.62 | 3563.25 | 3583.35 | +1790.25 |

- **Recovered DDM Parameters:** Boundary separation $a = 0.701$, Non-decision time $t_{nd} = 183.2\text{ ms}$, monotonic drift rate $v(c) \in [-0.03, 2.65]$.
- **Behavioral Curve Fit:** Psychometric $R^2 = 0.999$, Chronometric Mean RT $R^2 = 0.945$ (outperforming LBA $R^2 = 0.906$).

## Repository Structure
```text
DDM-Decision-Making-INCM/
├── README.md                          # Project documentation & usage instructions
├── requirements.txt                   # Python dependencies
├── run_all.py                         # Single-command end-to-end executable pipeline
├── src/
│   ├── ddm_model.py                   # Euler-Maruyama SDE solver & exact WFPT density
│   ├── lba_model.py                   # Brown & Heathcote (2008) LBA PDF/CDF & simulator
│   ├── dataset.py                     # IBL-protocol 2AFC behavioral benchmark generator
│   └── fitting.py                     # L-BFGS-B MLE optimization & AIC/BIC selection
├── notebooks/
│   └── DDM_INCM_Analysis.ipynb        # Interactive Jupyter / Colab demo notebook
├── results/
│   ├── fitted_params.json             # Saved MLE fitted model parameters
│   └── model_comparison.csv           # Quantitative AIC/BIC comparison table
└── figures/
    ├── fig1_ddm_trajectories.png      # Stochastic evidence accumulation paths
    ├── fig2_rt_distributions.png      # Empirical vs. analytical RT distributions
    ├── fig3_psychometric_chronometric.png # Joint accuracy & mean RT curves
    ├── fig4_model_comparison_aic.png  # Drift rate recovery & AIC/BIC bars
    └── fig5_parameter_sensitivity.png # Speed-Accuracy Trade-Off (SAT) heatmaps
```

## Quick Start (Live Demo & Reproduction)
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the complete pipeline (simulates data, fits DDM/LBA/Null, saves parameters, and regenerates all 5 figures):**
   ```bash
   python run_all.py
   ```
3. **Or run interactively in Jupyter / Google Colab:**
   ```bash
   jupyter notebook notebooks/DDM_INCM_Analysis.ipynb
   ```

## References
1. R. Ratcliff and G. McKoon, "The Diffusion Decision Model: Theory and Data for Two-Choice Decision Tasks," *Neural Computation*, vol. 20, no. 4, pp. 873–922, 2008.
2. D. J. Navarro and I. G. Fuss, "Fast and accurate calculations for first-passage times in Wiener diffusion models," *Journal of Mathematical Psychology*, vol. 53, no. 4, pp. 222–230, 2009.
3. S. D. Brown and A. Heathcote, "The simplest complete model of choice response time: Linear ballistic accumulation," *Cognitive Psychology*, vol. 57, no. 3, pp. 153–178, 2008.
4. The International Brain Laboratory et al., "Standardized and reproducible measurement of decision-making in mice," *eLife*, vol. 10, e63711, 2021.
