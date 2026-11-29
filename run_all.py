"""
Main executable pipeline for INCM Final Project:
Modeling Evidence Accumulation in Decision-Making using the Drift Diffusion Model
Author: Manali Gupta (Roll No: 2025204024), IIIT Hyderabad

Run:
    python run_all.py
"""

import os
import json
import csv
import numpy as np
import matplotlib.pyplot as plt

from src.dataset import generate_ibl_benchmark
from src.ddm_model import wfpt_pdf, simulate_ddm_em, analytical_sat_grid
from src.lba_model import simulate_lba
from src.fitting import fit_ddm_mle, fit_lba_mle, fit_null_mle


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("1. Generating IBL-protocol 2AFC benchmark dataset (N = 6,000 trials)...")
    data_c, data_choice, data_rt, meta = generate_ibl_benchmark(n_per_contrast=1000, seed=42)
    contrasts = meta["contrasts"]

    print("2. Fitting Standard DDM, Simplified LBA, and Null Baseline via MLE...")
    ddm_res = fit_ddm_mle(data_c, data_choice, data_rt, contrasts)
    lba_res = fit_lba_mle(data_c, data_choice, data_rt, contrasts)
    null_res = fit_null_mle(data_choice, data_rt)

    print(f"   Standard DDM   | NLL: {ddm_res['nll']:.2f} | AIC: {ddm_res['aic']:.2f} | BIC: {ddm_res['bic']:.2f}")
    print(f"   Simplified LBA | NLL: {lba_res['nll']:.2f} | AIC: {lba_res['aic']:.2f} | BIC: {lba_res['bic']:.2f}")
    print(f"   Null Baseline  | NLL: {null_res['nll']:.2f} | AIC: {null_res['aic']:.2f} | BIC: {null_res['bic']:.2f}")

    print("3. Simulating posterior predictions (5,000 trials per contrast)...")
    np.random.seed(123)
    emp_acc, emp_rt_mean, emp_rt_sem = [], [], []
    ddm_acc, ddm_rt_mean = [], []
    lba_acc, lba_rt_mean = [], []
    ddm_sim_rts = {}

    for idx, c in enumerate(contrasts):
        m = data_c == c
        emp_acc.append(data_choice[m].mean())
        emp_rt_mean.append(data_rt[m].mean())
        emp_rt_sem.append(data_rt[m].std() / np.sqrt(m.sum()))

        ch_d, rt_d = simulate_ddm_em(ddm_res["drifts"][idx], ddm_res["a"], ddm_res["t_nd"], s=1.0, dt=0.001, n_trials=5000)
        ddm_acc.append(ch_d.mean())
        ddm_rt_mean.append(rt_d.mean())
        ddm_sim_rts[c] = (ch_d, rt_d)

        v_p = lba_res["v_base"] + lba_res["dv"][idx]
        v_n = lba_res["v_base"] - lba_res["dv"][idx]
        ch_l, rt_l = simulate_lba(v_p, v_n, 1.0, lba_res["A"], lba_res["b"], lba_res["t_nd"], n_trials=5000)
        lba_acc.append(ch_l.mean())
        lba_rt_mean.append(rt_l.mean())

    r2_psy_ddm = 1 - np.sum((np.array(emp_acc) - np.array(ddm_acc)) ** 2) / np.sum((np.array(emp_acc) - np.mean(emp_acc)) ** 2)
    r2_chr_ddm = 1 - np.sum((np.array(emp_rt_mean) - np.array(ddm_rt_mean)) ** 2) / np.sum((np.array(emp_rt_mean) - np.mean(emp_rt_mean)) ** 2)
    r2_psy_lba = 1 - np.sum((np.array(emp_acc) - np.array(lba_acc)) ** 2) / np.sum((np.array(emp_acc) - np.mean(emp_acc)) ** 2)
    r2_chr_lba = 1 - np.sum((np.array(emp_rt_mean) - np.array(lba_rt_mean)) ** 2) / np.sum((np.array(emp_rt_mean) - np.mean(emp_rt_mean)) ** 2)

    print(f"   Psychometric R^2: DDM = {r2_psy_ddm:.4f}, LBA = {r2_psy_lba:.4f}")
    print(f"   Chronometric R^2: DDM = {r2_chr_ddm:.4f}, LBA = {r2_chr_lba:.4f}")

    # Save fitted parameters ("weights") and comparison CSV
    saved_params = {
        "ddm": {k: v for k, v in ddm_res.items() if k != "params"},
        "lba": {k: v for k, v in lba_res.items() if k != "params"},
        "null": {k: v for k, v in null_res.items() if k != "params"},
        "r2": {
            "ddm_psychometric": float(r2_psy_ddm),
            "ddm_chronometric": float(r2_chr_ddm),
            "lba_psychometric": float(r2_psy_lba),
            "lba_chronometric": float(r2_chr_lba),
        },
    }
    with open("results/fitted_params.json", "w") as f:
        json.dump(saved_params, f, indent=2)

    with open("results/model_comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Model", "Parameters_k", "NLL", "AIC", "BIC", "Delta_AIC_vs_DDM"])
        for res in [ddm_res, lba_res, null_res]:
            w.writerow([res["model"], res["k"], f"{res['nll']:.2f}", f"{res['aic']:.2f}", f"{res['bic']:.2f}", f"{res['aic'] - ddm_res['aic']:+.2f}"])

    print("4. Generating 5 publication-grade figures in figures/ ...")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "figure.dpi": 300,
    })
    NAVY, TEAL, CORAL, AMBER, LIGHT_BG = "#1E3A5F", "#0D9488", "#E11D48", "#D97706", "#F8FAFC"
    x_pos = np.arange(len(contrasts))
    x_labels = ["0%", "6.25%", "12.5%", "25%", "50%", "100%"]

    # Figure 1: Trajectories
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    fig.patch.set_facecolor("white")
    np.random.seed(7)
    for ax, (title, v_val, col) in zip(
        axes,
        [
            (f"Low Contrast (6.25%, v = {ddm_res['drifts'][1]:.2f})", ddm_res["drifts"][1], TEAL),
            (f"High Contrast (100%, v = {ddm_res['drifts'][5]:.2f})", ddm_res["drifts"][5], NAVY),
        ],
    ):
        ax.set_facecolor(LIGHT_BG)
        _, _, paths = simulate_ddm_em(v_val, ddm_res["a"], 0.0, s=1.0, dt=0.001, n_trials=25, max_t=1.5, return_paths=18)
        t_grid = np.arange(paths.shape[1]) * 1.0
        for p in range(paths.shape[0]):
            valid = ~np.isnan(paths[p])
            c_line = col if paths[p, valid][-1] >= 0 else CORAL
            ax.plot(t_grid[valid], paths[p, valid], color=c_line, alpha=0.55, linewidth=1.15)
        t_mean = np.linspace(0, 1200, 200)
        ax.plot(t_mean, np.clip(v_val * (t_mean / 1000.0), -ddm_res["a"], ddm_res["a"]), color="#0F172A", linestyle="--", linewidth=2.0, label="Mean Drift (v·t)")
        ax.axhline(ddm_res["a"], color=TEAL, linewidth=2.2, label=f"Upper Boundary (+a = +{ddm_res['a']:.2f})")
        ax.axhline(-ddm_res["a"], color=CORAL, linewidth=2.2, label=f"Lower Boundary (-a = -{ddm_res['a']:.2f})")
        ax.axhline(0, color="#94A3B8", linestyle=":", linewidth=1.0)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0F172A", pad=8)
        ax.set_xlabel("Decision Time (ms)", fontsize=10, fontweight="bold")
        ax.set_xlim(0, 1200)
        ax.set_ylim(-ddm_res["a"] - 0.15, ddm_res["a"] + 0.15)
        ax.grid(True, alpha=0.6)
    axes[0].set_ylabel("Accumulated Evidence x(t)", fontsize=10, fontweight="bold")
    axes[1].legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="white")
    fig.suptitle("Euler-Maruyama Stochastic Trajectories of Evidence Accumulation", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig("figures/fig1_ddm_trajectories.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 2: RT Distributions
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), sharey=True)
    fig.patch.set_facecolor("white")
    for ax, c_val, title in zip(axes, [0.0, 0.125, 1.0], ["0% Contrast (Ambiguous)", "12.5% Contrast (Intermediate)", "100% Contrast (Easy)"]):
        ax.set_facecolor(LIGHT_BG)
        emp_rts_ms = data_rt[data_c == c_val] * 1000
        bins = np.linspace(150, 1600, 32)
        ax.hist(emp_rts_ms, bins=bins, density=True, color="#94A3B8", alpha=0.55, edgecolor="#475569", linewidth=0.6, label="Empirical (IBL-Calibrated)")
        t_grid_s = np.linspace(ddm_res["t_nd"] + 0.005, 1.6, 300)
        c_idx = int(np.where(contrasts == c_val)[0][0])
        v_fit = ddm_res["drifts"][c_idx]
        pdf_tot = (wfpt_pdf(t_grid_s - ddm_res["t_nd"], v_fit, ddm_res["a"]) + wfpt_pdf(t_grid_s - ddm_res["t_nd"], -v_fit, ddm_res["a"])) / 1000.0
        ax.plot(t_grid_s * 1000, pdf_tot, color=NAVY, linewidth=2.3, label="DDM Analytical Fit")
        q10, _, q90 = np.percentile(emp_rts_ms, [10, 50, 90])
        ax.axvline(q10, color=TEAL, linestyle="--", linewidth=1.3, label=f"10th pct: {q10:.0f} ms")
        ax.axvline(q90, color=CORAL, linestyle=":", linewidth=1.5, label=f"90th pct: {q90:.0f} ms")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Reaction Time (ms)", fontsize=9.5, fontweight="bold")
        ax.set_xlim(150, 1600)
        ax.grid(True, alpha=0.6)
        ax.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white")
    axes[0].set_ylabel("Probability Density", fontsize=9.5, fontweight="bold")
    fig.suptitle("Empirical vs. DDM-Predicted Reaction Time Distributions (Leading Edge & Right Tail)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("figures/fig2_rt_distributions.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 3: Psychometric & Chronometric Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("white")
    ax1.set_facecolor(LIGHT_BG)
    ax1.plot(x_pos, np.array(emp_acc) * 100, "o", color="#0F172A", markersize=8, label="Empirical Data", zorder=5)
    ax1.plot(x_pos, np.array(ddm_acc) * 100, "-", color=NAVY, linewidth=2.4, label=f"DDM Fit ($R^2={r2_psy_ddm:.3f}$)", zorder=4)
    ax1.plot(x_pos, np.array(lba_acc) * 100, "--", color=AMBER, linewidth=2.0, label=f"LBA Fit ($R^2={r2_psy_lba:.3f}$)", zorder=3)
    ax1.set_xticks(x_pos); ax1.set_xticklabels(x_labels); ax1.set_ylim(42, 103)
    ax1.set_xlabel("Visual Stimulus Contrast", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Choice Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_title("Psychometric Curve", fontsize=11.5, fontweight="bold")
    ax1.grid(True, alpha=0.6); ax1.legend(loc="lower right", fontsize=8.5, facecolor="white")

    ax2.set_facecolor(LIGHT_BG)
    ax2.errorbar(x_pos, np.array(emp_rt_mean) * 1000, yerr=np.array(emp_rt_sem) * 1000 * 1.96, fmt="o", color="#0F172A", markersize=7.5, capsize=4, label="Empirical Mean RT (±95% CI)", zorder=5)
    ax2.plot(x_pos, np.array(ddm_rt_mean) * 1000, "-", color=NAVY, linewidth=2.4, label=f"DDM Fit ($R^2={r2_chr_ddm:.3f}$)", zorder=4)
    ax2.plot(x_pos, np.array(lba_rt_mean) * 1000, "--", color=AMBER, linewidth=2.0, label=f"LBA Fit ($R^2={r2_chr_lba:.3f}$)", zorder=3)
    ax2.set_xticks(x_pos); ax2.set_xticklabels(x_labels)
    ax2.set_xlabel("Visual Stimulus Contrast", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Mean Reaction Time (ms)", fontsize=10, fontweight="bold")
    ax2.set_title("Chronometric Curve", fontsize=11.5, fontweight="bold")
    ax2.grid(True, alpha=0.6); ax2.legend(loc="upper right", fontsize=8.5, facecolor="white")
    fig.suptitle("Joint Prediction of Choice Accuracy and Response Timing Across Stimulus Difficulty", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("figures/fig3_psychometric_chronometric.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 4: Drift Rate Recovery & AIC/BIC
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    fig.patch.set_facecolor("white")
    ax1.set_facecolor(LIGHT_BG)
    ax1.plot(x_pos, meta["true_drifts"], "s--", color="#64748B", linewidth=1.6, markersize=6, label="Generating Drift $v(c)$")
    ax1.plot(x_pos, ddm_res["drifts"], "o-", color=TEAL, linewidth=2.5, markersize=8, label="MLE Fitted DDM Drift $\hat{v}(c)$")
    for i, v_f in enumerate(ddm_res["drifts"]):
        ax1.annotate(f"{v_f:.2f}", (x_pos[i], v_f), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x_pos); ax1.set_xticklabels(x_labels); ax1.set_ylim(-0.35, 3.2)
    ax1.set_xlabel("Visual Stimulus Contrast", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Fitted Drift Rate v (a.u./s)", fontsize=10, fontweight="bold")
    ax1.set_title("Systematic Drift Rate Scaling with Contrast", fontsize=11, fontweight="bold")
    ax1.grid(True, alpha=0.6); ax1.legend(loc="lower right", fontsize=8.5, facecolor="white")

    ax2.set_facecolor(LIGHT_BG)
    models = ["Standard DDM\n(k = 8)", "Simplified LBA\n(k = 10)", "Null Baseline\n(k = 3)"]
    aics = [ddm_res["aic"], lba_res["aic"], null_res["aic"]]
    bics = [ddm_res["bic"], lba_res["bic"], null_res["bic"]]
    bx = np.arange(len(models)); width = 0.34
    b1 = ax2.bar(bx - width / 2, aics, width, color=NAVY, label="AIC (Lower is Better)")
    b2 = ax2.bar(bx + width / 2, bics, width, color=TEAL, label="BIC (Lower is Better)")
    for bar in b1:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
    for bar in b2:
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50, f"{bar.get_height():.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=TEAL)
    ax2.set_xticks(bx); ax2.set_xticklabels(models, fontsize=9.5, fontweight="bold"); ax2.set_ylim(0, max(bics) * 1.18)
    ax2.set_ylabel("Information Criterion Value", fontsize=10, fontweight="bold")
    ax2.set_title("Quantitative Goodness-of-Fit (AIC & BIC)", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.6); ax2.legend(loc="upper left", fontsize=8.5, facecolor="white")
    fig.suptitle("Parameter Recovery and Quantitative Model Selection (DDM vs. LBA vs. Null)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("figures/fig4_model_comparison_aic.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 5: SAT Sensitivity Landscape
    a_grid = np.linspace(0.35, 1.15, 9)
    v_grid = np.linspace(0.4, 2.8, 9)
    acc_mat, rt_mat = analytical_sat_grid(a_grid, v_grid, ddm_res["t_nd"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("white")
    im1 = ax1.imshow(acc_mat, origin="lower", aspect="auto", cmap="YlGnBu", vmin=55, vmax=100)
    ax1.set_xticks(np.arange(0, len(v_grid), 2)); ax1.set_xticklabels([f"{v:.1f}" for v in v_grid[::2]])
    ax1.set_yticks(np.arange(0, len(a_grid), 2)); ax1.set_yticklabels([f"{a:.2f}" for a in a_grid[::2]])
    ax1.set_xlabel("Drift Rate v (Evidence Quality)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Boundary Separation a (Conservatism)", fontsize=10, fontweight="bold")
    ax1.set_title("Choice Accuracy Landscape (%)", fontsize=11, fontweight="bold")
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04).set_label("Accuracy (%)", fontsize=9)

    im2 = ax2.imshow(rt_mat, origin="lower", aspect="auto", cmap="YlOrRd")
    ax2.set_xticks(np.arange(0, len(v_grid), 2)); ax2.set_xticklabels([f"{v:.1f}" for v in v_grid[::2]])
    ax2.set_yticks(np.arange(0, len(a_grid), 2)); ax2.set_yticklabels([f"{a:.2f}" for a in a_grid[::2]])
    ax2.set_xlabel("Drift Rate v (Evidence Quality)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Boundary Separation a (Conservatism)", fontsize=10, fontweight="bold")
    ax2.set_title("Mean Reaction Time Landscape (ms)", fontsize=11, fontweight="bold")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04).set_label("Mean RT (ms)", fontsize=9)

    a_fit_y = (ddm_res["a"] - a_grid[0]) / (a_grid[-1] - a_grid[0]) * (len(a_grid) - 1)
    ax1.axhline(a_fit_y, color="#0F172A", linestyle="--", linewidth=1.8, label=f"Fitted a = {ddm_res['a']:.2f}")
    ax2.axhline(a_fit_y, color="#0F172A", linestyle="--", linewidth=1.8, label=f"Fitted a = {ddm_res['a']:.2f}")
    ax1.legend(loc="lower right", fontsize=8.5, facecolor="white")
    ax2.legend(loc="upper right", fontsize=8.5, facecolor="white")
    fig.suptitle("Speed-Accuracy Trade-Off (SAT) Sensitivity Landscape Across (v, a) Space", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig("figures/fig5_parameter_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Done! All results saved to results/ and all 5 figures saved to figures/.")


if __name__ == "__main__":
    main()
