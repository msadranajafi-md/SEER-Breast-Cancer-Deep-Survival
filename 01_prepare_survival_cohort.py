"""
Build the Project 2 survival and competing-risks cohort (NIH SEER 2004-2023):
- Restrict to first-primary, histologically confirmed invasive female breast cancer
- Require valid positive follow-up (survival_days > 0) and known cause of death
- Compute continuous survival time in years and competing-risk labels
  (0=Censored, 1=Breast Cancer, 2=Cardiovascular, 3=Other Non-BC)
- Plot 20-year Aalen-Johansen Cumulative Incidence Functions (CIF)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import AalenJohansenFitter

P2_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(P2_DIR, "data")
OUT_DIR = os.path.join(P2_DIR, "outputs")

DEFAULT_CLEAN_PQ = os.path.join(
    os.path.dirname(P2_DIR), "SBMU_Breast_Cancer_AI", "data", "clean_seer_breast.parquet"
)
CLEAN_PQ = os.environ.get("SEER_CLEAN_PQ", DEFAULT_CLEAN_PQ)
OUT_PQ = os.path.join(DATA_DIR, "p2_survival_cohort.parquet")


def plot_cif(ax, durations, events, title):
    styles = [
        (1, "Breast Cancer Death", "#c0392b", "-"),
        (2, "Cardiovascular Death", "#2980b9", "-"),
        (3, "Other Non-Cancer Death", "#7f8c8d", "--"),
    ]
    for event_id, label, color, ls in styles:
        ajf = AalenJohansenFitter(calculate_variance=False)
        ajf.fit(durations, events, event_of_interest=event_id)
        cif = ajf.cumulative_density_.iloc[:, 0] * 100.0
        ax.plot(cif.index, cif.values, label=label, color=color, linestyle=ls, lw=2.3)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Follow-up Time (Years)")
    ax.set_ylabel("Cumulative Incidence (%)")
    ax.set_xlim(0, 20)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(CLEAN_PQ):
        raise FileNotFoundError(
            f"Harmonized SEER Parquet not found at: {CLEAN_PQ}\n"
            "Set SEER_CLEAN_PQ or place clean_seer_breast.parquet in data/."
        )

    print("Loading harmonized SEER dataset...")
    df = pd.read_parquet(CLEAN_PQ)
    print(f"1. Valid female cohort (2000-2023): {len(df):,}")

    # 2004-2023 provides harmonized Summary Stage & up to 20 years of follow-up
    df = df[df["year_dx"] >= 2004].copy()
    print(f"2. Diagnosis years 2004-2023: {len(df):,}")

    # First-primary tumors, one record per unique patient
    df = df[df["is_first_primary"]].drop_duplicates(subset=["patient_id"], keep="first").copy()
    print(f"3. First-primary tumors (unique patients): {len(df):,}")

    # Invasive histology-confirmed breast cancer
    df = df[
        df["histology_confirmed"]
        & (df["stage_group"] != "Stage 0")
        & (df["summary_stage"] != "In situ")
    ].copy()
    print(f"4. Histologically confirmed invasive breast cancer: {len(df):,}")

    # Require survival_days > 0 and known cause of death for competing risks
    df = df[(df["survival_days"] > 0) & (df["event_competing"] != -1)].copy()
    df["survival_years"] = (df["survival_days"] / 365.25).astype("float32")
    df["event_os"] = (df["event_competing"] > 0).astype("int8")
    print(f"5. Final Project 2 survival cohort: {len(df):,}")

    labels = {
        0: "Alive / Censored",
        1: "Breast Cancer Death",
        2: "Cardiovascular Death",
        3: "Other Non-Cancer Death",
    }
    print("\nCompeting-risk outcome distribution (2004-2023):")
    vc = df["event_competing"].value_counts().sort_index()
    for k, v in vc.items():
        print(f"  [{k}] {labels[k]:24s}: {v:,} ({v / len(df) * 100:.2f}%)")

    med_fu = df.loc[df["event_competing"] == 0, "survival_years"].median()
    print(f"\nMedian follow-up among censored survivors: {med_fu:.2f} years")
    print(f"Max follow-up: {df['survival_years'].max():.2f} years")

    df.to_parquet(OUT_PQ, index=False, compression="snappy")
    print(f"\nSaved survival cohort: {OUT_PQ}")

    # Plot 20-year Aalen-Johansen Cumulative Incidence Functions
    print("\nComputing Aalen-Johansen Cumulative Incidence curves...")
    t_binned = np.maximum(np.round(df["survival_years"].values, 1), 0.1)
    ev = df["event_competing"].values

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))
    plot_cif(
        axes[0],
        t_binned,
        ev,
        f"Overall 20-Year Competing Risks CIF (n = {len(df):,})",
    )

    mask_elder_loc = (df["age"] >= 70) & (df["summary_stage"] == "Localized")
    plot_cif(
        axes[1],
        t_binned[mask_elder_loc],
        ev[mask_elder_loc],
        f"Age >= 70 & Localized Stage (n = {mask_elder_loc.sum():,})",
    )

    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "p2_competing_risks_cif.png")
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved competing-risks CIF figure: {fig_path}")


if __name__ == "__main__":
    main()