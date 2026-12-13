# Heterogeneous Treatment Effects of Early Vasopressors in Hypotensive ICU Patients

**Author:** Eduard Bueno  
**Project:** Project 202C  

## Overview

This project investigates the causal impact and heterogeneous treatment effects (HTE) of early vasopressor administration on 28-day mortality among ICU patients experiencing hypotension. To address confounding by indication (e.g., sicker patients being prioritized for vasopressors), this pipeline combines Bayesian propensity score estimation via Stochastic Gradient Langevin Dynamics (SGLD/SGMCMC) with Generalized Random Forests (Causal Forests) and compares the approach against a parametric logistic regression baseline.

---

## Dataset

This analysis uses the **MIMIC-IV** (Medical Information Mart for Intensive Care IV) critical care database, accessed and processed in R using the `ricu` package (`miiv` source).

**Core Tables Utilized:**
* `chartevents` — Vital signs, GCS components, and charted lab values
* `inputevents` — Vasopressor infusions and intravenous (IV) fluid administrations
* `labevents` — Serum lactate and creatinine laboratory measurements
* `icustays` — ICU stay identifiers and length of stay (`los`)
* `patients` — Patient demographics (`anchor_age`, `gender`) and date of death (`dod`)
* `admissions` — Admission-level metadata
* `d_items` — Item ID dictionary used to verify clinical labels and drug variants

---

## Cohort Definition & Causal Framework

### Cohort Inclusion & Exclusion Criteria
1. **Shock Onset ($t_0$):** Patients with documented hypotension, defined as the first recorded Mean Arterial Pressure (MAP) strictly between $30$ and $65\text{ mmHg}$ (`itemid`: `220052`, `220181`, `224322`, `225312`).
2. **Minimum ICU Stay:** Patients must have an ICU length of stay (`los`) $\ge 1.0$ day (surviving $> 24$ hours in the ICU).
3. **Complete Effect Modifier:** Patients with missing baseline lactate values are excluded from the final analytic cohort.

### Variable Roles

| Role | Variable | Definition & Time Window |
| :--- | :--- | :--- |
| **Exposure ($W$ / $X$)** | `early_vasopressor` | Binary indicator (`1` if Norepinephrine, Epinephrine, Vasopressin, Phenylephrine, or Dopamine—including valid infusion variants—was initiated within $[-1, +6]$ hours of $t_0$; `0` otherwise). |
| **Outcome ($Y$)** | `mortality_28d` | Binary indicator (`1` if death occurred within $28$ days / $672$ hours of $t_0$; `0` otherwise). |
| **Effect Modifier ($V$)** | `v_lactate` | Maximum baseline serum lactate within $[-6, 0]$ hours of $t_0$. Also stratified into clinical severity categories: *Normal* ($< 2.0$), *Mildly Elevated* ($2.0\text{--}4.0$), *Elevated/Critical* ($4.0\text{--}10.0$), and *Severe/Life-Threatening* ($\ge 10.0$). |
| **Confounders ($Z$)** | `initial_map` | Initial MAP at $t_0$ (proxy for immediate circulatory failure). |
| | `z_hr`, `z_rr` | Maximum Heart Rate and Respiratory Rate within $[-6, 0]$ hours of $t_0$. |
| | `z_gcs` | Last valid total Glasgow Coma Scale score (Eye + Verbal + Motor, $\ge 3$) within $[-12, 0]$ hours of $t_0$ (neurological organ failure proxy). |
| | `z_creatinine` | Maximum serum creatinine within $[-12, 0]$ hours of $t_0$ (renal organ failure proxy). |
| | `z_total_fluids` | Total pre-shock IV fluid volume administered within $[-24, 0]$ hours of $t_0$. |
| | `anchor_age`, `is_male` | Baseline patient demographics. |

---

## Data Cleaning & Missingness Considerations

Clinical EHR data contains recording artifacts and non-random missingness. The following preprocessing steps were considered and implemented:

* **Biologically Implausible Artifacts:**
  * MAP values $\le 30$ or $\ge 65\text{ mmHg}$ were excluded when defining hypotension onset.
  * Creatinine values $> 30$, Heart Rate $> 300$, Respiratory Rate $> 100$, and Lactate $> 50$ (or infinite) were treated as data-entry artifacts and converted to `NA`.
  * Total GCS scores $> 15$ were capped at $15$; scores $< 3$ were filtered out prior to aggregation.
* **Missingness Diagnostics (Pre-Shock Fluids):**
  * Little's MCAR test (`naniar::mcar_test`) and missingness upset plots were run to evaluate whether missing fluid volumes were Missing Completely at Random.
  * An **Active Charting Sanity Check** was conducted to verify whether patients with missing fluid records still had active vital signs charted in `chartevents`. Based on this check, missing fluid volumes were imputed as `0` (reflecting that fluids were clinically not administered rather than unrecorded).
* **Imputation Strategy:**
  * `z_hr`, `z_rr`, `z_creatinine`: Median imputation.
  * `z_gcs`: Imputed as `15` (normal awake/alert baseline).
  * `z_total_fluids`: Imputed as `0`.

---

## Methodology & Modeling Pipeline

1. **Bayesian Propensity Score Estimation (SGMCMC):**
   * Implemented a custom **Stochastic Gradient Langevin Dynamics (SGLD)** logistic regression sampler on standardized covariates to estimate posterior parameter distributions and generate Bayesian propensity scores ($\hat{W}$).
   * Benchmarked computational runtime against a standard full-batch Random Walk Metropolis MCMC implementation (`MCMCpack::MCMClogit`).
2. **Non-Parametric Causal Inference (SGMCMC-GRF):**
   * Fitted a **Causal Forest** (`grf::causal_forest` with $2,000$ trees) using raw covariates for interpretable tree splits and the SGMCMC Bayesian propensity scores as `W.hat`.
   * Estimated Individualized / Conditional Average Treatment Effects (CATE), Overall Average Treatment Effect (ATE), and Effect of Treatment on the Treated (ETT).
3. **Parametric Baseline (Logistic Regression + G-Computation):**
   * Fitted a standard logistic regression (`glm`) including an interaction term between `early_vasopressor` and `v_lactate_cat`.
   * Used G-computation (counterfactual prediction under treated vs. control scenarios) to derive baseline ATE and subgroup CATEs for structural comparison against the Causal Forest.
4. **Diagnostics & Visualizations:**
   * **Positivity / Overlap:** Density plots of Bayesian propensity scores across treatment and control arms.
   * **Baseline Confounding:** ECDF, density, and proportional bar plots for pre-shock fluids, initial MAP, and gender.
   * **Heterogeneity Analysis:** Comparative forest plots (SGMCMC-GRF vs. Baseline Logistic) and conditional treatment effect curves across serum lactate, initial MAP, pre-shock fluid deciles, and gender.

---

## Prerequisites & Setup

### R Packages Required
```r
install.packages(c(
  "dplyr",
  "tidyr",
  "ricu",
  "naniar",
  "ggplot2",
  "grf",
  "MCMCpack",
  "data.table"
))
```

### Data Access
Access to MIMIC-IV requires credentialed access via [PhysioNet](https://physionet.org/). Once downloaded, set your local data path before running the R Markdown file:

```r
Sys.setenv(RICU_DATA_PATH = "path/to/your/mimiciv/directory")
```

### Running the Analysis
1. Clone this repository.
2. Update `RICU_DATA_PATH` in the first code chunk of `Project_202C.Rmd`.
3. Knit the `.Rmd` file to PDF or run the chunks interactively in RStudio.
