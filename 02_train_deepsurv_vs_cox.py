"""
Benchmark classical Cox Proportional Hazards (lifelines) vs. GPU-accelerated DeepSurv (pycox)
for 20-year overall survival on 975,282 SEER breast cancer patients (2004-2023).
Also caches train/val/test preprocessed arrays for Step 4 (DeepHit competing risks).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torchtuples as tt
from pycox.models import CoxPH
from pycox.evaluation import EvalSurv
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import scipy.integrate
if not hasattr(scipy.integrate, "simps"):
    scipy.integrate.simps = lambda y, x=None, **kw: scipy.integrate.simpson(y, x=x, **kw)

P2_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(P2_DIR, "data")
OUT_DIR = os.path.join(P2_DIR, "outputs")
MODEL_DIR = os.path.join(P2_DIR, "models")

COHORT_PQ = os.path.join(DATA_DIR, "p2_survival_cohort.parquet")
CACHE_NPZ = os.path.join(DATA_DIR, "p2_preprocessed_cache.npz")

# 21 predictors consistently collected across the entire 2004-2023 window
NUM_COLS = [
    "age",
    "income_k",
    "tumor_size_mm",
    "nodes_examined",
    "nodes_positive",
    "positive_node_ratio",
    "days_to_treatment",
]
CAT_COLS = [
    "race_origin",
    "marital_status",
    "urban_rural",
    "primary_site",
    "laterality",
    "histology_group",
    "grade",
    "summary_stage",
    "ln_status",
    "er_status",
    "pr_status",
    "surgery_type",
    "radiation",
    "chemotherapy",
]
FEATURE_COLS = NUM_COLS + CAT_COLS


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    print("Loading Project 2 survival cohort...")
    df = pd.read_parquet(COHORT_PQ)

    # Monthly resolution in years (0.083 to 20.0) keeps Breslow hazard grids fast & exact
    durations = np.maximum(np.round(df["survival_years"].values * 12.0) / 12.0, 1.0 / 12.0).astype("float32")
    events_comp = df["event_competing"].values.astype("int64")
    events_os = df["event_os"].values.astype("int64")

    # Patient-disjoint stratified split: 70% Train / 15% Val / 15% Test
    idx_all = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, random_state=42, stratify=events_comp
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=42, stratify=events_comp[idx_temp]
    )

    print(f"Split sizes -> Train: {len(idx_train):,} | Val: {len(idx_val):,} | Test: {len(idx_test):,}")

    # Fit preprocessing strictly on Train set
    print("Fitting preprocessing pipeline on Train set...")
    X_raw = df[FEATURE_COLS].copy()
    for c in CAT_COLS:
        X_raw[c] = X_raw[c].fillna("Unknown").astype(str)

    preprocessor = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imp", SimpleImputer(strategy="median", add_indicator=True)),
                ("sc", StandardScaler()),
            ]),
            NUM_COLS,
        ),
        (
            "cat",
            OneHotEncoder(sparse_output=False, handle_unknown="ignore"),
            CAT_COLS,
        ),
    ])

    X_train = preprocessor.fit_transform(X_raw.iloc[idx_train]).astype("float32")
    X_val = preprocessor.transform(X_raw.iloc[idx_val]).astype("float32")
    X_test = preprocessor.transform(X_raw.iloc[idx_test]).astype("float32")
    feature_names = preprocessor.get_feature_names_out()
    print(f"Processed feature matrix shape -> Train: {X_train.shape}")

    t_train, t_val, t_test = durations[idx_train], durations[idx_val], durations[idx_test]
    e_train, e_val, e_test = events_os[idx_train], events_os[idx_val], events_os[idx_test]
    ec_train, ec_val, ec_test = events_comp[idx_train], events_comp[idx_val], events_comp[idx_test]

    # Cache preprocessed splits for Step 4 (DeepHit Competing Risks)
    np.savez(
        CACHE_NPZ,
        X_train=X_train, X_val=X_val, X_test=X_test,
        t_train=t_train, t_val=t_val, t_test=t_test,
        ec_train=ec_train, ec_val=ec_val, ec_test=ec_test,
        feature_names=feature_names,
    )
    print(f"Cached preprocessed arrays to: {CACHE_NPZ}")

    # Stratified 25,000-patient test subset for fast O(N^2) Antolini C-td and IBS evaluation
    _, sub_idx = train_test_split(
        np.arange(len(idx_test)), test_size=25000, random_state=42, stratify=ec_test
    )
    X_test_sub = X_test[sub_idx]
    t_test_sub = t_test[sub_idx]
    e_test_sub = e_test[sub_idx]

    # =========================================================================
    # 1. Classical Cox Proportional Hazards (lifelines)
    # =========================================================================
    print("\n[1/2] Fitting classical Cox PH model (penalizer=0.05)...")
    df_cox_train = pd.DataFrame(X_train, columns=feature_names)
    df_cox_train["duration"] = t_train
    df_cox_train["event"] = e_train

    cph = CoxPHFitter(penalizer=0.05)
    cph.fit(df_cox_train, duration_col="duration", event_col="event", show_progress=True)

    df_cox_test = pd.DataFrame(X_test, columns=feature_names)
    risk_cox_full = cph.predict_log_partial_hazard(df_cox_test).values
    c_harrell_cox = concordance_index(t_test, -risk_cox_full, e_test)

    # =========================================================================
    # 2. DeepSurv (pycox CoxPH neural network on GPU)
    # =========================================================================
    print("\n[2/2] Training DeepSurv neural network on GPU...")
    in_features = X_train.shape[1]
    net = tt.practical.MLPVanilla(
        in_features=in_features,
        num_nodes=[128, 64, 32],
        out_features=1,
        batch_norm=True,
        dropout=0.1,
        output_bias=False,
    )
    deepsurv = CoxPH(net, tt.optim.Adam(lr=1e-3), device=device)
    callbacks = [tt.callbacks.EarlyStopping(patience=6)]

    log = deepsurv.fit(
        X_train,
        (t_train, e_train),
        batch_size=4096,
        epochs=50,
        callbacks=callbacks,
        verbose=True,
        val_data=(X_val, (t_val, e_val)),
        val_batch_size=4096,
    )

    _ = deepsurv.compute_baseline_hazards(batch_size=8192)
    risk_deep_full = deepsurv.predict(X_test, batch_size=8192).reshape(-1)
    c_harrell_deep = concordance_index(t_test, -risk_deep_full, e_test)

    torch.save(deepsurv.net.state_dict(), os.path.join(MODEL_DIR, "p2_deepsurv_weights.pt"))

    # =========================================================================
    # Time-Dependent Evaluation (Antolini C-td & Integrated Brier Score)
    # =========================================================================
    print("\nEvaluating time-dependent survival curves (C-td & IBS, 1 to 15 years)...")
    surv_deep = deepsurv.predict_surv_df(X_test_sub, batch_size=8192)
    time_grid_eval = surv_deep.index.values

    df_cox_sub = pd.DataFrame(X_test_sub, columns=feature_names)
    surv_cox = cph.predict_survival_function(df_cox_sub, times=time_grid_eval)
    surv_cox.columns = range(len(X_test_sub))

    ibs_grid = np.linspace(1.0, 15.0, 29)

    ev_cox = EvalSurv(surv_cox, t_test_sub, e_test_sub, censor_surv="km")
    ctd_cox = ev_cox.concordance_td("antolini")
    ibs_cox = ev_cox.integrated_brier_score(ibs_grid)

    ev_deep = EvalSurv(surv_deep, t_test_sub, e_test_sub, censor_surv="km")
    ctd_deep = ev_deep.concordance_td("antolini")
    ibs_deep = ev_deep.integrated_brier_score(ibs_grid)

    metrics_df = pd.DataFrame([
        {
            "Model": "Cox PH (Linear Baseline)",
            "Harrell_C_FullTest": round(c_harrell_cox, 4),
            "Antolini_Ctd_25k": round(ctd_cox, 4),
            "IBS_1_to_15yr": round(ibs_cox, 4),
        },
        {
            "Model": "DeepSurv (GPU Neural Net)",
            "Harrell_C_FullTest": round(c_harrell_deep, 4),
            "Antolini_Ctd_25k": round(ctd_deep, 4),
            "IBS_1_to_15yr": round(ibs_deep, 4),
        },
    ])
    print("\n--- Project 2 Overall Survival Benchmark (Test Set, n=146,293) ---")
    print(metrics_df.to_string(index=False))
    metrics_df.to_csv(os.path.join(OUT_DIR, "p2_deepsurv_vs_cox_metrics.csv"), index=False)

    # =========================================================================
    # Plot Training Loss & Risk-Stratified 20-Year Kaplan-Meier Curves
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    hist_df = log.to_pandas()
    axes[0].plot(hist_df.index + 1, hist_df["train_loss"], label="Train Loss (Neg. Partial Log-Lik)", lw=2, color="#2980b9")
    axes[0].plot(hist_df.index + 1, hist_df["val_loss"], label="Validation Loss", lw=2, color="#e74c3c")
    axes[0].set_title("DeepSurv Training Convergence on RTX 3050 GPU", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cox Partial Log-Likelihood Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Stratify unseen test patients into tertiles by DeepSurv predicted risk
    tertiles = pd.qcut(risk_deep_full, q=3, labels=["Low Risk (Bottom 33%)", "Intermediate Risk (Mid 33%)", "High Risk (Top 33%)"])
    km_colors = {"Low Risk (Bottom 33%)": "#27ae60", "Intermediate Risk (Mid 33%)": "#f39c12", "High Risk (Top 33%)": "#c0392b"}

    for grp in ["Low Risk (Bottom 33%)", "Intermediate Risk (Mid 33%)", "High Risk (Top 33%)"]:
        mask = np.asarray(tertiles == grp)
        kmf = KaplanMeierFitter()
        kmf.fit(t_test[mask], event_observed=e_test[mask], label=grp)
        kmf.plot_survival_function(ax=axes[1], ci_show=True, color=km_colors[grp], lw=2.2)

    axes[1].set_title("20-Year Test Survival Stratified by DeepSurv Risk Tertiles", fontweight="bold")
    axes[1].set_xlabel("Follow-up Time (Years)")
    axes[1].set_ylabel("Overall Survival Probability")
    axes[1].set_xlim(0, 20)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "p2_deepsurv_training_and_risk_groups.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"\nSaved DeepSurv figure: {fig_path}")


if __name__ == "__main__":
    main()