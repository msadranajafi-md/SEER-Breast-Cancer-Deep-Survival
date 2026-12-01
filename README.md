# Deep Survival, Competing Risks & Time-Dependent XAI in Breast Cancer (NIH SEER 2004-2023)

**Author:** Sadra Najafi (Medical Student & Clinical AI Researcher)  
**Focus:** Time-to-Event Deep Learning (`DeepSurv`, `DeepHit`), Cardio-Oncology Competing Risks, Aalen-Johansen Cumulative Incidence, and Time-Dependent Integrated Gradients XAI

---

## Project Overview

Fixed-horizon binary mortality classifiers discard censored patients and ignore competing non-cancer causes of death. In long-term breast cancer survivorship, **cardiovascular mortality** becomes a primary competing risk, particularly among older patients with localized disease.

This standalone repository trains GPU-accelerated **Deep Learning Survival (`DeepSurv`)** and **3-Way Competing-Risks (`DeepHit`)** neural networks on **975,282 invasive female breast cancer patients** from the **NIH SEER 17 Registry (2004-2023, up to 20 years of follow-up)**, paired with **time-dependent and dual-cause Integrated Gradients explainability**.

### Repository Structure
~~~text
├── 01_prepare_survival_cohort.py          # CONSORT cohort selection (2004-2023) & Aalen-Johansen CIF
├── 02_train_deepsurv_vs_cox.py            # Cox PH vs. GPU DeepSurv overall survival benchmark
├── 03_train_deephit_competing_risks.py    # 3-way competing-risks DeepHit & permutation importance
├── 04_explain_deephit_xai.py              # Time-dependent & patient-level Integrated Gradients XAI
├── outputs/                               # Publication-grade figures
├── requirements.txt
├── LICENSE                                # MIT License (code only)
└── .gitignore                             # Excludes raw/cached SEER data and model checkpoints
~~~

---

## 1. Cohort & Cardio-Oncology Competing Risks (2004-2023)

* **Source Cohort (`2000-2023` harmonized female records):** `1,424,810`
* **Analytic Cohort (`2004-2023`, first-primary, histologically confirmed invasive, valid positive follow-up & known cause of death):** **`975,282` patients**
  * `[0]` Alive / Censored: `726,611` (`74.50%`) — median follow-up `7.18` years (max `20.00` years)
  * `[1]` Breast Cancer Death: `123,073` (`12.62%`)
  * `[2]` Cardiovascular Death: `43,089` (`4.42%`)
  * `[3]` Other Non-Cancer Death: `82,509` (`8.46%`)
* **Splits (Stratified by Competing Event):** Train `682,697` (70%) | Validation `146,292` (15%) | Test `146,293` (15%), using `21` predictors consistently collected across all 20 years (`75` encoded features).

Among patients aged 70+ with localized disease (`n = 178,610`), empirical Aalen-Johansen curves show cardiovascular mortality overtaking breast cancer mortality around year 4 and reaching nearly 2.5x breast cancer mortality by year 20.

![Competing Risks Aalen-Johansen CIF](outputs/p2_competing_risks_cif.png)

---

## 2. Overall Survival Benchmark: Classical Cox PH vs. DeepSurv (GPU)

Evaluated on the unseen test set (`n = 146,293`; time-dependent `C-td` and Integrated Brier Score evaluated on a stratified `25,000`-patient test subset over `1-15` years):

| Model | Harrell C-Index (Full Test) | Antolini C-td (1-15 yr) | Integrated Brier Score (Lower = Better) |
| :--- | :---: | :---: | :---: |
| **DeepSurv (GPU Neural Net)** | **0.8222** | **0.8213** | **0.1118** |
| **Cox PH (Linear Baseline)** | 0.8095 | 0.8075 | 0.1178 |

Stratifying unseen test patients into DeepSurv risk tertiles yields clean separation across the full 20-year horizon (~82% vs. ~55% vs. ~14% 20-year survival).

![DeepSurv Convergence and Risk Tertiles](outputs/p2_deepsurv_training_and_risk_groups.png)

---

## 3. 3-Way Competing Risks with DeepHit (GPU)

A shared-representation, cause-specific `DeepHit` network (`40` discrete time bins across 20 years) jointly predicts cumulative incidence for Breast Cancer Death, Cardiovascular Death, and Other Non-Cancer Death:

| Competing Cause | Unseen Test Events | Antolini C-td | Integrated Brier Score (1-15 yr) |
| :--- | :---: | :---: | :---: |
| **Breast Cancer Death** | `18,461` | **0.8159** | `0.0847` |
| **Cardiovascular Death** | `6,463` | **0.8159** | `0.0343` |
| **Other Non-Cancer Death** | `12,377` | **0.7918** | `0.0621` |

* **Divergent Patient Risk Profiles:** In a younger patient with high-grade regional ER-negative disease (Profile A), breast cancer mortality dominates (~36.5% by year 18). In an older patient with localized grade 2 ER-positive disease (Profile B), predicted cardiovascular mortality surpasses breast cancer mortality from year 1 onward.
* **Cause-Specific Permutation Importance:** Breast cancer death is driven primarily by stage, tumor size, positive lymph nodes, and grade, whereas cardiovascular death is dominated by age alongside radiation, chemotherapy, and socioeconomic factors (`income_k`).

![DeepHit Patient Trajectories](outputs/p2_deephit_patient_trajectories.png)

![DeepHit Feature Importance](outputs/p2_deephit_feature_importance.png)

---

## 4. Time-Dependent & Dual-Cause Explainable AI (Integrated Gradients)

Using exact differentiable `DeepHit` CIF outputs verified against `pycox.predict_cif` (`max abs diff = 1.19e-07`), **Integrated Gradients** decomposes risk predictions in percentage points across horizons (`2.1` to `17.9` years):

* **Temporal Dynamics:** For breast cancer mortality, `grade` impact plateaus after ~5 years while `tumor_size_mm` and `summary_stage` compound long-term. For cardiovascular mortality, `age` attribution climbs from `<1%` at year 2 to `~8.8%` risk points by year 18 alongside `marital_status`, `radiation`, and `income_k`.
* **Dual-Cause Patient Explanation (Profile B):** At 10 years, `Localized` stage (`-2.8%`) and `PR+` (`-1.8%`) lower breast cancer risk, while `surgery_type = None` (`+5.0%`, reflecting non-surgical frailty selection) and `age = 77` push cardiovascular risk (`26.0%`, vs. `2.0%` baseline) above breast cancer risk (`24.0%`).

![Time-Dependent XAI](outputs/p2_deephit_time_dependent_xai.png)

![Patient Dual-Cause XAI](outputs/p2_deephit_patient_xai_dual.png)

---

## Reproducibility & Data Use Agreement

* **Setup:** `pip install -r requirements.txt` (PyTorch CUDA recommended; trained and evaluated on NVIDIA RTX 3050).
* **Run Order:** `01_prepare_survival_cohort.py` -> `02_train_deepsurv_vs_cox.py` -> `03_train_deephit_competing_risks.py` -> `04_explain_deephit_xai.py`.
* **NIH SEER Compliance:** Raw and preprocessed SEER patient data (`data/`, `*.parquet`, `*.npz`) and model weights (`models/`, `*.pt`) are excluded via `.gitignore` per the NIH SEER Data Use Agreement.
* **Disclaimer:** Code is released under the MIT License for academic research and educational demonstration, not for clinical decision-making.
