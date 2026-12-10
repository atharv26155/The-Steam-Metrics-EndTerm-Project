# Steam Games (2021–2025) — Scalable ML, Sampling & Coresets (Part 2)
### CSE558 Data Science — Monsoon 2026, IIIT-Delhi | End-Term Course Project

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Course](https://img.shields.io/badge/Course-CSE558%20Data%20Science-orange.svg)]()
[![Guidelines](https://img.shields.io/badge/Guidelines-30%2F30%20PASS-brightgreen.svg)](GUIDELINE_COMPLIANCE_REPORT.md)
[![Reproducible](https://img.shields.io/badge/Reproducibility-Seed%20558-success.svg)]()

### Team: **The Steam Metrics**
| # | Name | Roll Number |
|---|---|---|
| 1 | **Atharv Goel** | `MT26155` |
| 2 | **Ishwaani Batra** | `MT26166` |

---

## 1. Overview & Continuity from Part 1 (Mid-Term)

This Part 2 (End-Term) project extends our [Mid-Term confirmatory analysis](README.md) on the **Steam Games Dataset (2021–2025)** (`65,521` raw records → `65,449` cleaned records) into **scalable supervised machine learning** using **row importance sampling**, **rank-aware SVD leverage score sampling**, and **sensitivity-based coresets**, benchmarked against **uniform sampling** across 5 repeated trials.

- **Problem Statement:** Binary classification predicting `has_rec = (recommendations > 0)`, indicating whether a Steam title achieves a positive stored recommendation count (`12.17%` positive in training, `12.18%` positive in testing).
- **Primary Model:** L2-regularized **Logistic Regression** (`C = 1.0`, `solver = "lbfgs"`, `max_iter = 1000`, `tol = 1e-4`), selected for its smooth convex per-point loss, native `sample_weight` support, and directly comparable parameter vector $x^* \in \mathbb{R}^{84}$.
- **Comparison Models:** `HistGradientBoostingClassifier` and `RandomForestClassifier` (100 trees) evaluated on the same full-data split.

---

## 2. Deliverable Files

```text
.
├── steam_metrics_endterm_part2_final.ipynb          # Final executed Part 2 notebook (8/8 cells, 0 warnings)
├── Steam_Games_EndTerm_Presentation_Final.pptx      # Final 8-slide presentation with team details & math formatting
├── final_experiment_results.json                    # Single-source-of-truth results exported from final run
├── final_plots/                                     # High-DPI (200 DPI) PNGs for Plots 1–5 & sensitivity histogram
├── FINAL_CHANGELOG.md                               # Detailed changelog of notebook & presentation updates
├── GUIDELINE_COMPLIANCE_REPORT.md                   # 30-item compliance audit against CSE558_EndTerm_Guidelines.pdf
├── NOTEBOOK_PPT_CONSISTENCY_REPORT.md               # Cross-check confirming exact notebook–PPT synchronization
├── README_PART2.md                                  # Part 2 documentation (this file)
├── steam_metrics_analysis_final .ipynb              # Original Part 1 (Mid-Term) notebook (preserved)
└── README.md                                        # Original Part 1 (Mid-Term) documentation (preserved)
```

---

## 3. Experimental Protocol & Methodological Guardrails

1. **Split Once, Before Anything Else:** Cleaned records (`65,449`) are split **80/20 stratified by `has_rec`** (`SEED = 558`) *before* any vocabulary extraction or scaling (`X_train`: `52,359` rows; `X_test`: `13,090` rows).
2. **Train-Only Encoding & Standardization:** Genre (`22`), category (`54`), and release-year (`5`) vocabularies plus `log_price` and `is_free` (**83 features**, `5,432,267` matrix entries) and `StandardScaler` are fit strictly on `df_train`. Unseen test tags (`0` genres, `0` categories) are safely ignored.
3. **Validation-Based Summary Size Selection:** An independent 80/20 stratified split inside `df_train` (`41,887` sub-train / `10,472` validation) with its own vocabulary and scaler selects the common operating sample budget **`CHOSEN_M = 2,500` draws** (`4.77%` of training budget; smallest $m$ within `1.0 pp` of full validation Accuracy & Macro-F1 with $\ge 2.0\times$ speed-up). `X_test` is used strictly for final scoring.
4. **Five Repetitions Per Size:** Every summary budget $m \in \{250, 500, 1000, 2500, 5000, 10000\}$ is repeated **5 times** (`REP_SEEDS = [101, 202, 303, 404, 505]`), reporting **medians** and **min–max error bars**.
5. **Hansen–Hurwitz Inverse-Probability Weights:** Because draws are independent **with replacement**, weighted summaries use $v_j = 1 / (m \cdot p_{i_j})$ and uniform baselines use $v_j = n / m$, ensuring $\mathbb{E}[\sum_{j=1}^m v_j] = n_{\text{train}}$ and preserving the fixed L2 regularization scale $\frac{1}{2C}\|w\|_2^2$.

---

## 4. Scaling & Coreset Methods

- **Row L2-Norm Importance Sampling:** $p_i \propto \|X_i\|_2^2 + 10^{-12}$, upweighting rare genre/category combinations and extreme prices with minimal build overhead (`0.0117s` at $m = 2{,}500$).
- **Rank-Aware SVD Leverage Score Sampling:** Computed via `np.linalg.svd(X_train, full_matrices=False)` with tolerance $\text{tol} = \max(n, d) \cdot \epsilon \cdot \sigma_1$, identifying numerical rank **`82 / 83`** (due to standardized year-dummy collinearity).
- **Sensitivity-Based Coreset (150 Rough Fits):** For each of the 6 sizes $\times$ 5 repetitions, 5 fresh rough models (`m_rough = 500`, unique seeds) are fit to compute estimated sensitivities:
  $$s_i = \max_{t \in \{1..5\}} \left[ \frac{f_i(\tilde{x}_t)}{F(P, \omega, \tilde{x}_t)} + \frac{1}{n} \right], \qquad S = \sum_{i=1}^n s_i, \qquad p_i = \frac{s_i}{S}, \qquad v_j = \frac{1}{m \cdot p_{i_j}}$$

---

## 5. Key Final Results (at Validation-Selected Budget `m = 2,500` Draws)

### Full-Dataset Model Comparison (`n_train = 52,359`, `n_test = 13,090`)
| Model | Train Time (s) | Test Accuracy | Test Pos-F1 | Test Macro-F1 | Test Log-Loss |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression (Primary, C=1.0)** | **0.2338** | **0.9057** | **0.4469** | **0.6977** | **0.2524** |
| HistGradientBoostingClassifier | 1.1377 | 0.9112 | 0.5101 | 0.7307 | 0.2395 |
| Random Forest (100 trees) | 0.8810 | 0.9028 | 0.5104 | 0.7282 | 0.4963 |

*(Full Logistic Regression 5-run median $T_{\text{full}} = 0.2338\text{ s}$, $\text{opt} = 13{,}386.36$, $\|x^*\|_2 = 3.3634$, normalized $\|\nabla_w F\|_\infty / n = 7.26 \times 10^{-5} \le 10^{-4}$.)*

### Summary Methods vs. Full Model & Paired Uniform Baselines (`m = 2,500` Draws, `4.77%` Budget)
| Method | Unique Rows | Test Acc ($\Delta$) | Pos-F1 ($\Delta$) | Macro-F1 ($\Delta$) | Total Time | Speed-up | Train Gap | Param $L_2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full Model | 52,359 | 0.9057 (0.0000) | 0.4469 (0.0000) | 0.6977 (0.0000) | 0.2338s | 1.00× | 0.00000 | 0.0000 |
| **Row L2-Norm (Sampling)** | 2,025 | 0.8998 (-0.0059) | 0.4381 (-0.0088) | 0.6917 (-0.0060) | 0.0308s | **7.59×** | — | — |
| **SVD Leverage (Sampling)** | 1,993 | 0.9024 (-0.0033) | 0.4501 (+0.0032) | 0.6983 (+0.0006) | 0.3102s | 0.75× | — | — |
| Uniform (Sampling Exp) | 2,436 | 0.8990 (-0.0066) | 0.4431 (-0.0038) | 0.6938 (-0.0039) | 0.0209s | 11.19× | — | — |
| **Sensitivity Coreset** | 2,255 | **0.9031 (-0.0025)** | **0.4558 (+0.0089)** | **0.7015 (+0.0038)** | 0.1213s | **1.93×** | **0.03726** | **0.2526** |
| Uniform (Coreset Exp) | 2,445 | 0.8982 (-0.0075) | 0.4366 (-0.0104) | 0.6899 (-0.0078) | 0.0190s | 12.29× | 0.08435 | 0.4826 |

- **Coreset Gains over Uniform:** `2.26×` smaller Training Gap (`0.03726` vs. `0.08435`), `1.91×` smaller Parameter $L_2$ Difference (`0.2526` vs. `0.4826`), and `3.66×` smaller Supplementary Mean-Normalized Test Gap (`0.02194` vs. `0.08027`).
- **Log-Log Convergence Slopes (Plot 3 vs. Plot 5):** Sensitivity Coreset `-1.354` vs. `-0.745` (`1.82×` ratio); Uniform `-1.398` vs. `-0.758` (`1.84×` ratio), consistent with local quadratic Taylor behavior around $x^*$.
- **Honest Trade-Offs:** Uniform sampling is faster end-to-end (`11.19×` / `12.29×`) because it has near-zero build cost; exact SVD Leverage (`0.75×`) is slower than a single full fit due to `0.2908s` SVD overhead; and Official Plot 4 (`|F(P_test, ω, y*)/F(P, ω, x*) - 1|`) plateaus near `~0.75` for both Coreset (`0.74451`) and Uniform (`0.72993`) because $|P_{\text{test}}| / |P_{\text{train}}| = 13{,}090 / 52{,}359 \approx 0.25$.

---

## 6. How to Reproduce

1. Ensure `data/raw/steam_data_2021_2025.csv` is present in the project directory.
2. Open [steam_metrics_endterm_part2_final.ipynb](steam_metrics_endterm_part2_final.ipynb) in Jupyter / VS Code and **Run All** cells (`Python 3.12`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`).
3. Running the notebook regenerates all plots in `final_plots/` and exports `final_experiment_results.json`.
