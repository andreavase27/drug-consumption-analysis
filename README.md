# Who Uses Cocaine, Heroin and LSD?
### A Supervised and Unsupervised Statistical Learning Analysis

Statistical Learning project — M.Sc. in Data Science for Economics and Health, Università degli Studi di Milano (2025–2026).

This project investigates which **psychological and demographic factors** are most associated with the use of three drugs with very different pharmacological profiles — **cocaine, heroin, and LSD** — using both supervised and unsupervised learning on the [UCI Drug Consumption dataset](https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified) (1,877 observations after cleaning, 11 predictors).

📄 **[Full report (PDF)](report.pdf)** · 🎞️ **[Slides (PDF)](slides.pdf)** · 💻 **[R script](analysis.R)**

---

## Research Question

Which factors predict the use of each drug, and how does their importance vary across substances? The analysis combines:

- **Supervised learning** — three logistic regressions (one per drug) as the core inferential tool, benchmarked against Random Forest and Naive Bayes for predictive performance (10-fold CV, AUC on a held-out test set).
- **Unsupervised learning** — PCA and k-means clustering on the seven NEO-FFI-R / BIS-11 / ImpSS personality traits, with clusters profiled afterwards using demographics and drug use.

## Key Findings

1. **A "disinhibition core" predicts use of all three drugs.** Sensation Seeking (SS) and Openness (Oscore) are positive and significant for cocaine, heroin, and LSD alike — e.g., each additional SD of SS multiplies the odds of LSD use by **1.56**.

![Logistic regression coefficients per drug](figures/fig_dotwhisker.png)

2. **Each drug also has a distinct psychological signature.** Neuroticism matters for heroin (OR 1.38) and cocaine, but not LSD; introversion (negative Escore) is specific to LSD; low Conscientiousness is specific to cocaine.

3. **Clustering recovers the same structure without ever seeing drug labels.** K-means on personality traits alone splits the sample into a "controlled" and a "disinhibited" group — the latter uses **2–3× more** across all drugs (cocaine 60% vs 29%, heroin 23% vs 7%, LSD 59% vs 27%).

![Drug use rates per cluster](figures/fig_heatmap_consumption.png)

4. **No flexible model beats logistic regression.** Random Forest and Naive Bayes achieve virtually identical AUCs (0.74–0.82), suggesting the relationships are largely linear in log-odds space — so the interpretable model costs nothing in predictive power.

5. **Class imbalance handled explicitly.** Heroin (15% users) breaks the default 0.5 threshold (sensitivity as low as 0.09 despite AUC ≈ 0.80); re-thresholding via the **Youden criterion** on out-of-fold CV predictions raises logistic sensitivity from 0.19 to **0.86**.

![Heroin predicted probability distributions and Youden threshold](figures/fig_heroin_density.png)

6. **A cautionary tale on sampling artifacts.** The "USA" country level is the strongest predictor in every model — but the sample is self-selected and country-imbalanced, so this is treated as a recruitment artifact, not a real effect. Adjusting for country also *reverses* the sign of the age effect (a confounding check verified with nested models).

7. **Similar AUC does not mean trustworthy probabilities.** A calibration analysis on the test set (reliability curves, Brier score, calibration intercept and slope) shows that logistic regression is well calibrated for all three drugs (slope 0.85–1.07, intercept close to 0) and improves the Brier score by 16–26% over a prevalence-only baseline. Naive Bayes, despite a comparable AUC, produces overconfident probabilities (slope 0.31–0.51): for heroin its Brier score (0.120) is barely better than always predicting the prevalence (0.125). Discrimination and calibration answer different questions, and the second matters whenever predicted probabilities feed a decision.

![Calibration curves on the test set](figures/fig_calibration.png)

## Methods at a Glance

| Step | Techniques |
|---|---|
| Data cleaning | Factor recoding, sparse-level merging, honesty check (fictitious drug "Semeron") |
| EDA | Boxplots by trait, prevalence tables, phi correlations, multicollinearity (GVIF) |
| Supervised | Logistic regression (inference), Random Forest, Naive Bayes; 10-fold CV; test-set AUC; Youden threshold |
| Unsupervised | PCA (58% variance in 2 PCs), k-means (k=2 via silhouette), cluster profiling |
| Calibration | Reliability curves, Brier score vs prevalence baseline, calibration intercept & slope |

## Repository Structure

```
drug-consumption-analysis/
├── README.md
├── analysis.R               # full pipeline: data cleaning → EDA → supervised → unsupervised
├── calibration_extension.R  # extension: calibration analysis of the fitted models
├── report.pdf               # full written report
├── slides.pdf               # presentation slides
└── figures/                 # plots exported by the scripts 
```

## How to Run

Requires R (≥ 4.2) with:

```r
install.packages(c("car", "broom", "dplyr", "tidyr", "ggplot2", "caret",
                   "randomForest", "naivebayes", "pROC", "flextable", "cluster"))
```

1. Download the [UCI Drug Consumption dataset](https://archive.ics.uci.edu/dataset/373/drug+consumption+quantified) as `drug_consumption.data` into the project root.
2. Run the main pipeline:
   ```r
   source("analysis.R")
   ```
3. Run the calibration extension (it reuses the models fitted in `analysis.R`):
   ```r
   source("calibration_extension.R")
   ```

Figures are saved as PNG via `ggsave()`.

## Limitations

Self-selected, English-speaking sample (external validity limited to this population); observational and cross-sectional design (associations, not causation); weak cluster structure (silhouette ≈ 0.19 — a disinhibition *continuum* rather than discrete types).

## Author

**Andrea Vaselli** — M.Sc. student in Data Science for Economics and Health, Università degli Studi di Milano.
Dataset: Fehrman et al., UCI Machine Learning Repository.
