"""
Train a GPU-accelerated DeepHit competing-risks neural network (pycox) to jointly model:
  Cause 1: Breast Cancer Death
  Cause 2: Cardiovascular Death
  Cause 3: Other Non-Cancer Death
Evaluates cause-specific C-td, IBS, grouped clinical feature importance, and 20-year patient CIF trajectories.
"""

import os
import scipy.integrate
if not hasattr(scipy.integrate, "simps"):
    scipy.integrate.simps = lambda y, x=None, **kw: scipy.integrate.simpson(y, x=x, **kw)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchtuples as tt
from pycox.models import DeepHit
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from pycox.evaluation import EvalSurv
from sklearn.model_selection import train_test_split

P2_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(P2_DIR, "data")
OUT_DIR = os.path.join(P2_DIR, "outputs")
MODEL_DIR = os.path.join(P2_DIR, "models")

CACHE_NPZ = os.path.join(DATA_DIR, "p2_preprocessed_cache.npz")
COHORT_PQ = os.path.join(DATA_DIR, "p2_survival_cohort.parquet")

NUM_COLS = [
    "age", "income_k", "tumor_size_mm", "nodes_examined",
    "nodes_positive", "positive_node_ratio", "days_to_treatment",
]
CAT_COLS = [
    "race_origin", "marital_status", "urban_rural", "primary_site",
    "laterality", "histology_group", "grade", "summary_stage",
    "ln_status", "er_status", "pr_status", "surgery_type",
    "radiation", "chemotherapy",
]
CLINICAL_GROUPS = NUM_COLS + CAT_COLS


class CauseSpecificNet(nn.Module):
    """DeepHit architecture: shared representation + residual skip + cause-specific heads."""

    def __init__(self, in_features, num_nodes_shared, num_nodes_indiv, num_risks, out_features, dropout=0.1):
        super().__init__()
        self.shared_net = tt.practical.MLPVanilla(
            in_features,
            num_nodes_shared[:-1],
            num_nodes_shared[-1],
            batch_norm=True,
            dropout=dropout,
        )
        self.risk_nets = nn.ModuleList([
            tt.practical.MLPVanilla(
                in_features + num_nodes_shared[-1],
                num_nodes_indiv,
                out_features,
                batch_norm=True,
                dropout=dropout,
            )
            for _ in range(num_risks)
        ])

    def forward(self, x):
        shared = self.shared_net(x)
        combined = torch.cat([x, shared], dim=1)
        out = [net(combined) for net in self.risk_nets]
        return torch.stack(out, dim=1)  # (batch_size, num_risks, out_features)


def map_features_to_groups(feature_names):
    group_map = {grp: [] for grp in CLINICAL_GROUPS}
    for idx, fname in enumerate(feature_names):
        if fname.startswith("num__missingindicator_"):
            base = fname.replace("num__missingindicator_", "")
            if base in group_map:
                group_map[base].append(idx)
        elif fname.startswith("num__"):
            base = fname.replace("num__", "")
            if base in group_map:
                group_map[base].append(idx)
        elif fname.startswith("cat__"):
            rest = fname.replace("cat__", "")
            for c in CAT_COLS:
                if rest.startswith(f"{c}_"):
                    group_map[c].append(idx)
                    break
    return {k: v for k, v in group_map.items() if len(v) > 0}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    print("Loading cached preprocessed arrays...")
    cache = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_val, X_test = cache["X_train"], cache["X_val"], cache["X_test"]
    t_train, t_val, t_test = cache["t_train"], cache["t_val"], cache["t_test"]
    ec_train, ec_val, ec_test = cache["ec_train"], cache["ec_val"], cache["ec_test"]
    feature_names = cache["feature_names"]

    # Discretize 20-year follow-up into 40 time bins while preserving exact competing event labels (0,1,2,3)
    num_durations = 40
    labtrans = LabTransDiscreteTime(num_durations)
    idx_train_dur, _ = labtrans.fit_transform(t_train, (ec_train > 0).astype(int))
    idx_val_dur, _ = labtrans.transform(t_val, (ec_val > 0).astype(int))
    y_train = (idx_train_dur, ec_train)
    y_val = (idx_val_dur, ec_val)

    in_features = X_train.shape[1]
    num_risks = 3
    out_features = labtrans.out_features

    net = CauseSpecificNet(
        in_features=in_features,
        num_nodes_shared=[128, 64],
        num_nodes_indiv=[64, 32],
        num_risks=num_risks,
        out_features=out_features,
        dropout=0.1,
    )

    model = DeepHit(
        net,
        tt.optim.Adam(lr=1e-3),
        alpha=0.2,
        sigma=0.1,
        duration_index=labtrans.cuts,
        device=device,
    )

    print("\nTraining 3-way Competing-Risks DeepHit on GPU (batch_size=1024)...")
    callbacks = [tt.callbacks.EarlyStopping(patience=5)]
    model.fit(
        X_train,
        y_train,
        batch_size=1024,
        epochs=35,
        callbacks=callbacks,
        verbose=True,
        val_data=(X_val, y_val),
        val_batch_size=1024,
    )
    torch.save(model.net.state_dict(), os.path.join(MODEL_DIR, "p2_deephit_weights.pt"))

    # Stratified 25,000-patient test subset for cause-specific C-td & IBS
    _, sub_idx = train_test_split(
        np.arange(len(X_test)), test_size=25000, random_state=42, stratify=ec_test
    )
    X_test_sub = X_test[sub_idx]
    t_test_sub = t_test[sub_idx]
    ec_test_sub = ec_test[sub_idx]

    print("\nPredicting Cumulative Incidence Functions (CIF) on 25,000 test patients...")
    cif = model.predict_cif(X_test_sub, batch_size=1024, to_cpu=True, numpy=True)

    cause_names = {
        0: (1, "Breast Cancer Death"),
        1: (2, "Cardiovascular Death"),
        2: (3, "Other Non-Cancer Death"),
    }
    ibs_grid = np.linspace(1.0, 15.0, 29)
    eval_rows = []

    for risk_idx, (cause_id, cname) in cause_names.items():
        surv_df = pd.DataFrame(1.0 - cif[risk_idx, :, :], index=labtrans.cuts)
        ev = EvalSurv(surv_df, t_test_sub, (ec_test_sub == cause_id).astype(int), censor_surv="km")
        ctd = ev.concordance_td("antolini")
        ibs = ev.integrated_brier_score(ibs_grid)
        eval_rows.append({
            "Competing_Cause": cname,
            "Test_Events_Total": int((ec_test == cause_id).sum()),
            "Antolini_Ctd": round(ctd, 4),
            "IBS_1_to_15yr": round(ibs, 4),
        })

    eval_df = pd.DataFrame(eval_rows)
    print("\n--- DeepHit Cause-Specific Performance (Unseen Test Cohort) ---")
    print(eval_df.to_string(index=False))
    eval_df.to_csv(os.path.join(OUT_DIR, "p2_deephit_competing_risks_metrics.csv"), index=False)

    # =========================================================================
    # Plot 1: Individualized 20-Year CIF Trajectories (2 Contrasting Test Patients)
    # =========================================================================
    df_full = pd.read_parquet(COHORT_PQ)
    idx_all = np.arange(len(df_full))
    _, idx_temp = train_test_split(idx_all, test_size=0.30, random_state=42, stratify=df_full["event_competing"].values)
    _, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=42, stratify=df_full["event_competing"].values[idx_temp])
    test_meta = df_full.iloc[idx_test].iloc[sub_idx].reset_index(drop=True)

    young_aggr = test_meta[
        (test_meta["age"] <= 48) & (test_meta["summary_stage"].isin(["Regional", "Distant"])) & (test_meta["grade"] == "Grade 3/4")
    ].index[0]
    older_loc = test_meta[
        (test_meta["age"] >= 75) & (test_meta["summary_stage"] == "Localized") & (test_meta["grade"].isin(["Grade 1", "Grade 2"]))
    ].index[0]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    mask_h = labtrans.cuts <= 18.0
    for ax, pos, title_prefix in [
        (axes[0], young_aggr, "Profile A: Younger High-Risk Breast Cancer"),
        (axes[1], older_loc, "Profile B: Older Localized Breast Cancer"),
    ]:
        row = test_meta.loc[pos]
        subtitle = f"Age {int(row['age'])}, {row['summary_stage']}, {row['grade']}, ER {row['er_status']}"
        ax.plot(labtrans.cuts[mask_h], cif[0, mask_h, pos] * 100, label="Breast Cancer Death", color="#c0392b", lw=2.5)
        ax.plot(labtrans.cuts[mask_h], cif[1, mask_h, pos] * 100, label="Cardiovascular Death", color="#2980b9", lw=2.5)
        ax.plot(labtrans.cuts[mask_h], cif[2, mask_h, pos] * 100, label="Other Non-Cancer Death", color="#7f8c8d", linestyle="--", lw=2)
        ax.set_title(f"{title_prefix}\n({subtitle})", fontweight="bold", fontsize=10.5)
        ax.set_xlabel("Time Since Diagnosis (Years)")
        ax.set_ylabel("Predicted Cumulative Incidence (%)")
        ax.set_xlim(0, 18)
        ax.set_ylim(0, max(45, np.max(cif[:, mask_h, pos]) * 118))
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    traj_path = os.path.join(OUT_DIR, "p2_deephit_patient_trajectories.png")
    plt.savefig(traj_path, dpi=300)
    plt.close()
    print(f"\nSaved patient CIF trajectories figure: {traj_path}")

    # =========================================================================
    # Plot 2: Grouped Permutation Importance (Breast Cancer vs Cardiovascular)
    # =========================================================================
    print("\nComputing grouped permutation feature importance (Breast Cancer vs. CVD)...")
    _, imp_idx = train_test_split(np.arange(len(X_test_sub)), test_size=8000, random_state=42, stratify=ec_test_sub)
    X_imp = X_test_sub[imp_idx].copy()
    t_imp = t_test_sub[imp_idx]
    ec_imp = ec_test_sub[imp_idx]

    cif_base = model.predict_cif(X_imp, batch_size=1024, to_cpu=True, numpy=True)
    base_ctd_bc = EvalSurv(pd.DataFrame(1.0 - cif_base[0, :, :], index=labtrans.cuts), t_imp, (ec_imp == 1).astype(int), censor_surv="km").concordance_td("antolini")
    base_ctd_cvd = EvalSurv(pd.DataFrame(1.0 - cif_base[1, :, :], index=labtrans.cuts), t_imp, (ec_imp == 2).astype(int), censor_surv="km").concordance_td("antolini")

    group_map = map_features_to_groups(feature_names)
    imp_rows = []
    rng = np.random.default_rng(42)

    for grp, col_indices in group_map.items():
        X_perm = X_imp.copy()
        perm_order = rng.permutation(len(X_perm))
        X_perm[:, col_indices] = X_perm[perm_order][:, col_indices]

        cif_p = model.predict_cif(X_perm, batch_size=1024, to_cpu=True, numpy=True)
        ctd_bc = EvalSurv(pd.DataFrame(1.0 - cif_p[0, :, :], index=labtrans.cuts), t_imp, (ec_imp == 1).astype(int), censor_surv="km").concordance_td("antolini")
        ctd_cvd = EvalSurv(pd.DataFrame(1.0 - cif_p[1, :, :], index=labtrans.cuts), t_imp, (ec_imp == 2).astype(int), censor_surv="km").concordance_td("antolini")

        imp_rows.append({
            "Feature": grp,
            "BC_Drop": max(0.0, base_ctd_bc - ctd_bc),
            "CVD_Drop": max(0.0, base_ctd_cvd - ctd_cvd),
        })

    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(os.path.join(OUT_DIR, "p2_deephit_feature_importance.csv"), index=False)

    top_bc = imp_df.sort_values("BC_Drop", ascending=True).tail(10)
    top_cvd = imp_df.sort_values("CVD_Drop", ascending=True).tail(10)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    axes[0].barh(top_bc["Feature"], top_bc["BC_Drop"], color="#c0392b")
    axes[0].set_title("Top Drivers of Breast Cancer Death (DeepHit)", fontweight="bold")
    axes[0].set_xlabel("C-td Drop on Permutation")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(top_cvd["Feature"], top_cvd["CVD_Drop"], color="#2980b9")
    axes[1].set_title("Top Drivers of Cardiovascular Death (DeepHit)", fontweight="bold")
    axes[1].set_xlabel("C-td Drop on Permutation")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    imp_fig = os.path.join(OUT_DIR, "p2_deephit_feature_importance.png")
    plt.savefig(imp_fig, dpi=300)
    plt.close()
    print(f"Saved feature importance figure: {imp_fig}")


if __name__ == "__main__":
    main()