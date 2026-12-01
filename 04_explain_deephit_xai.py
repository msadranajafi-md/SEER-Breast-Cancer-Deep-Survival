"""
Time-dependent and patient-level Explainable AI (XAI) for the trained DeepHit
competing-risks network using Integrated Gradients (exact completeness in % risk).
Outputs:
1. Time-dependent attribution trajectories (2 to 18 years) for Breast Cancer vs. CVD death
2. Dual-cause patient-level explanation at 10 years for Profile B (Older Localized patient)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torchtuples as tt
from pycox.models import DeepHit
from pycox.preprocessing.label_transforms import LabTransDiscreteTime
from sklearn.model_selection import train_test_split

P2_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(P2_DIR, "data")
OUT_DIR = os.path.join(P2_DIR, "outputs")
MODEL_DIR = os.path.join(P2_DIR, "models")

CACHE_NPZ = os.path.join(DATA_DIR, "p2_preprocessed_cache.npz")
COHORT_PQ = os.path.join(DATA_DIR, "p2_survival_cohort.parquet")
WEIGHTS_PT = os.path.join(MODEL_DIR, "p2_deephit_weights.pt")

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
    def __init__(self, in_features, num_nodes_shared, num_nodes_indiv, num_risks, out_features, dropout=0.1):
        super().__init__()
        self.shared_net = tt.practical.MLPVanilla(
            in_features, num_nodes_shared[:-1], num_nodes_shared[-1],
            batch_norm=True, dropout=dropout,
        )
        self.risk_nets = nn.ModuleList([
            tt.practical.MLPVanilla(
                in_features + num_nodes_shared[-1], num_nodes_indiv, out_features,
                batch_norm=True, dropout=dropout,
            )
            for _ in range(num_risks)
        ])

    def forward(self, x):
        shared = self.shared_net(x)
        combined = torch.cat([x, shared], dim=1)
        return torch.stack([net(combined) for net in self.risk_nets], dim=1)


def forward_cif(net, x):
    """Differentiable PyTorch mapping from input features to DeepHit CIF (B, 3, T)."""
    phi = net(x)
    zeros = torch.zeros(phi.size(0), 1, device=phi.device, dtype=phi.dtype)
    flat = torch.cat([phi.view(phi.size(0), -1), zeros], dim=1)
    pmf = torch.softmax(flat, dim=1)[:, :-1].view_as(phi)
    return torch.cumsum(pmf, dim=2)


def integrated_gradients(net, x_input, baseline, cause_idx, time_idx, steps=32):
    """Compute Integrated Gradients using midpoint Riemann rule."""
    alphas = (torch.arange(steps, device=x_input.device, dtype=x_input.dtype) + 0.5) / steps
    total_grads = torch.zeros_like(x_input)
    diff = x_input - baseline

    for alpha in alphas:
        x_interp = (baseline + alpha * diff).detach().requires_grad_(True)
        cif = forward_cif(net, x_interp)
        target = cif[:, cause_idx, time_idx].sum()
        grads = torch.autograd.grad(target, x_interp)[0]
        total_grads += grads

    return (diff * (total_grads / steps)).detach().cpu().numpy()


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


def aggregate_grouped_ig(ig_matrix, group_map):
    """Sum signed IG attributions across dummy/indicator columns per clinical variable."""
    return {grp: ig_matrix[:, idxs].sum(axis=1) for grp, idxs in group_map.items()}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")

    cache = np.load(CACHE_NPZ, allow_pickle=True)
    X_train, X_test = cache["X_train"], cache["X_test"]
    t_train, ec_train, ec_test = cache["t_train"], cache["ec_train"], cache["ec_test"]
    feature_names = cache["feature_names"]

    labtrans = LabTransDiscreteTime(40)
    labtrans.fit_transform(t_train, (ec_train > 0).astype(int))
    cuts = labtrans.cuts

    net = CauseSpecificNet(X_test.shape[1], [128, 64], [64, 32], 3, labtrans.out_features, dropout=0.1).to(device)
    net.load_state_dict(torch.load(WEIGHTS_PT, map_location=device, weights_only=True))

    # Verify differentiable forward_cif matches pycox predict_cif
    pycox_model = DeepHit(net, tt.optim.Adam(lr=1e-3), duration_index=cuts, device=device)
    cif_pycox = pycox_model.predict_cif(X_test[:100], batch_size=100, to_cpu=True, numpy=True)

    # torchtuples predict() flips net back to train() mode; enforce eval() for IG
    net.eval()
    with torch.no_grad():
        cif_torch = forward_cif(net, torch.tensor(X_test[:100], device=device)).cpu().numpy().transpose(1, 2, 0)
    max_diff = float(np.max(np.abs(cif_pycox - cif_torch)))
    print(f"Verified differentiable CIF vs. pycox predict_cif (max abs diff: {max_diff:.2e})")

    group_map = map_features_to_groups(feature_names)
    baseline_np = X_train.mean(axis=0, keepdims=True)
    baseline_t = torch.tensor(baseline_np, device=device, dtype=torch.float32)

    # =========================================================================
    # 1. Time-Dependent Attribution (Years 2, 5, 10, 15, 18) on 1,000 test patients
    # =========================================================================
    _, xai_idx = train_test_split(np.arange(len(X_test)), test_size=1000, random_state=42, stratify=ec_test)
    X_xai = torch.tensor(X_test[xai_idx], device=device, dtype=torch.float32)

    horizons = [2.0, 5.0, 10.0, 15.0, 18.0]
    horizon_bins = [int(np.argmin(np.abs(cuts - h))) for h in horizons]
    horizon_labels = [f"{cuts[b]:.1f}y" for b in horizon_bins]

    print("Computing time-dependent Integrated Gradients across 5 horizons...")
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    for ax, cause_idx, title in [
        (axes[0], 0, "Time-Dependent Drivers: Breast Cancer Death"),
        (axes[1], 1, "Time-Dependent Drivers: Cardiovascular Death"),
    ]:
        records = {grp: [] for grp in group_map}
        for b in horizon_bins:
            ig = integrated_gradients(net, X_xai, baseline_t, cause_idx, b, steps=32)
            grp_ig = aggregate_grouped_ig(ig, group_map)
            for grp, vals in grp_ig.items():
                records[grp].append(float(np.mean(np.abs(vals)) * 100.0))  # mean |% risk|

        df_time = pd.DataFrame(records, index=horizon_labels)
        top6 = df_time.mean(axis=0).sort_values(ascending=False).head(6).index.tolist()

        for grp in top6:
            ax.plot(df_time.index, df_time[grp], marker="o", lw=2.3, label=grp)

        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Prediction Horizon (Years Since Diagnosis)")
        ax.set_ylabel("Mean |Attribution| (% Risk Points)")
        ax.legend(loc="upper left")
        ax.grid(alpha=0.3)

    plt.tight_layout()
    time_xai_path = os.path.join(OUT_DIR, "p2_deephit_time_dependent_xai.png")
    plt.savefig(time_xai_path, dpi=300)
    plt.close()
    print(f"Saved time-dependent XAI plot: {time_xai_path}")

    # =========================================================================
    # 2. Dual-Cause Patient-Level Attribution at 10 Years (Profile B: Older Localized)
    # =========================================================================
    _, sub_idx = train_test_split(np.arange(len(X_test)), test_size=25000, random_state=42, stratify=ec_test)
    df_full = pd.read_parquet(COHORT_PQ)
    _, idx_temp = train_test_split(np.arange(len(df_full)), test_size=0.30, random_state=42, stratify=df_full["event_competing"].values)
    _, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=42, stratify=df_full["event_competing"].values[idx_temp])
    test_meta = df_full.iloc[idx_test].iloc[sub_idx].reset_index(drop=True)

    older_loc = test_meta[
        (test_meta["age"] >= 75) & (test_meta["summary_stage"] == "Localized") & (test_meta["grade"].isin(["Grade 1", "Grade 2"]))
    ].index[0]
    row = test_meta.loc[older_loc]

    x_patient = torch.tensor(X_test[sub_idx][older_loc : older_loc + 1], device=device, dtype=torch.float32)
    b_10 = int(np.argmin(np.abs(cuts - 10.0)))

    with torch.no_grad():
        cif_pat = forward_cif(net, x_patient)[0, :, b_10].cpu().numpy() * 100.0
        cif_base = forward_cif(net, baseline_t)[0, :, b_10].cpu().numpy() * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, cause_idx, cname in [
        (axes[0], 0, "Breast Cancer Death"),
        (axes[1], 1, "Cardiovascular Death"),
    ]:
        ig_p = integrated_gradients(net, x_patient, baseline_t, cause_idx, b_10, steps=64)
        grp_p = aggregate_grouped_ig(ig_p, group_map)
        s_contrib = pd.Series({k: float(v[0] * 100.0) for k, v in grp_p.items()})
        top_feats = s_contrib.reindex(s_contrib.abs().sort_values(ascending=True).tail(10).index)

        labels = []
        for feat in top_feats.index:
            val = row[feat]
            if isinstance(val, (float, np.floating)):
                val_str = "NaN" if pd.isna(val) else f"{val:.1f}"
            else:
                val_str = str(val)
            labels.append(f"{feat} = {val_str}")

        bar_colors = ["#c0392b" if v > 0 else "#2980b9" for v in top_feats.values]
        ax.barh(labels, top_feats.values, color=bar_colors)
        ax.axvline(0, color="black", lw=1)
        ax.set_title(
            f"10-Yr {cname} Attribution\n"
            f"(Baseline Avg: {cif_base[cause_idx]:.1f}% -> Patient: {cif_pat[cause_idx]:.1f}%)",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.set_xlabel("Contribution to 10-Year Risk (% Points vs. Average Patient)")
        ax.grid(axis="x", alpha=0.3)

    plt.suptitle(
        f"Profile B Dual-Cause Patient XAI (Age {int(row['age'])}, {row['summary_stage']}, {row['grade']}, ER {row['er_status']})",
        fontweight="bold",
        fontsize=12,
        y=1.02,
    )
    plt.tight_layout()
    pat_xai_path = os.path.join(OUT_DIR, "p2_deephit_patient_xai_dual.png")
    plt.savefig(pat_xai_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved patient dual-cause XAI plot: {pat_xai_path}")


if __name__ == "__main__":
    main()