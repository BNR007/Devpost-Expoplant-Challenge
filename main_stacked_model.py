"""
Best model so far: RandomForest + HistGradientBoosting + ExtraTrees, stacked
with a Logistic Regression meta-model.

Result on this dataset (80/20 stratified split, random_state=42):
    accuracy  = 0.877
    macro F1  = 0.848
    CANDIDATE recall = 0.662 (still the weakest class -- see note at the bottom)

Usage:
    python 04_best_stacked_model.py --input KOI_Cumulative_model_ready.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    RandomForestClassifier, HistGradientBoostingClassifier,
    ExtraTreesClassifier, StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score

EPS = 1e-9  # tiny number so we never divide by zero


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    # the one-hot "quarters" columns are too sparse/high-cardinality to help
    df = df.drop(columns=[c for c in df.columns if "quarters" in c])

    def ratio(a, b_err_col):
        # signal-to-noise: how big a value is relative to its own error bar
        return df[a] / (df[b_err_col].abs() + EPS)

    new_cols = {}

    # SNR for every measurement that has an error column
    snr_pairs = [
        ("koi_period", "koi_period_err1"), ("koi_depth", "koi_depth_err1"),
        ("koi_prad", "koi_prad_err1"), ("koi_duration", "koi_duration_err1"),
        ("koi_ror", "koi_ror_err1"), ("koi_dor", "koi_dor_err1"),
        ("koi_srho", "koi_srho_err1"), ("koi_impact", "koi_impact_err1"),
        ("koi_steff", "koi_steff_err1"), ("koi_srad", "koi_srad_err1"),
        ("koi_smass", "koi_smass_err1"), ("koi_insol", "koi_insol_err1"),
    ]
    for val, err in snr_pairs:
        new_cols[f"snr_{val}"] = ratio(val, err)

    # same idea, but for centroid/flux-weighted-motion offsets (catches blended stars)
    sig_pairs = [
        ("koi_dicco_msky", "koi_dicco_msky_err"), ("koi_dikco_msky", "koi_dikco_msky_err"),
        ("koi_fwm_srao", "koi_fwm_srao_err"), ("koi_fwm_sdeco", "koi_fwm_sdeco_err"),
        ("koi_fwm_prao", "koi_fwm_prao_err"), ("koi_fwm_pdeco", "koi_fwm_pdeco_err"),
    ]
    for val, err in sig_pairs:
        new_cols[f"sig_{val}"] = ratio(val, err)

    # log1p the skewed columns so a few extreme outliers don't dominate tree splits
    for c in ["koi_period", "koi_depth", "koi_prad", "koi_insol", "koi_srho",
              "koi_dor", "koi_model_snr", "koi_max_mult_ev", "koi_max_sngle_ev",
              "koi_num_transits"]:
        new_cols[f"log_{c}"] = np.log1p(df[c].clip(lower=0))

    # depth should match (Rp/Rstar)^2 -- if it doesn't, the fit or the star is off
    new_cols["depth_ror_consistency"] = df["koi_depth"] - (df["koi_ror"] ** 2) * 1e6

    # impact parameter should match dor * cos(inclination) -- flags bad transit fits
    new_cols["impact_incl_consistency"] = (
        df["koi_dor"] * np.cos(np.radians(df["koi_incl"])) - df["koi_impact"]
    )

    # stellar density should match smass/srad^3 -- flags bad stellar parameters
    new_cols["srho_smass_srad_consistency"] = (
        df["koi_srho"] - (df["koi_smass"] / df["koi_srad"].clip(lower=EPS) ** 3)
    )

    # color between each pair of adjacent photometric bands -- blended stars look off-color
    mags = ["koi_gmag", "koi_rmag", "koi_imag", "koi_zmag",
            "koi_jmag", "koi_hmag", "koi_kmag", "koi_kepmag"]
    for i in range(len(mags) - 1):
        new_cols[f"color_{mags[i]}_{mags[i+1]}"] = df[mags[i]] - df[mags[i + 1]]

    new_cols["centroid_method_ratio"] = df["koi_dicco_msky"] / (df["koi_dikco_msky"].abs() + EPS)
    new_cols["duration_period_ratio"] = df["koi_duration"] / (df["koi_period"] + EPS)

    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)  # ratios can blow up; zero them out
    return df


def build_stacked_model():
    # bagged trees -- stable, handles the imbalance via class_weight
    rf = RandomForestClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    # boosted trees -- our XGBoost stand-in, built into sklearn
    hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42)
    # extremely randomized trees -- adds a third, differently-biased opinion
    et = ExtraTreesClassifier(
        n_estimators=500, min_samples_leaf=2, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    # logistic regression learns how much to trust each of the three above
    return StackingClassifier(
        estimators=[("rf", rf), ("hgb", hgb), ("et", et)],
        final_estimator=LogisticRegression(max_iter=2000),
        n_jobs=-1, cv=3,
    )


def main(input_path: str):
    df = pd.read_csv(input_path)
    df = engineer_features(df)

    y = df["koi_disposition"]
    X = df.drop(columns=["koi_disposition"])
    print(f"Training on {X.shape[1]} features, {len(X)} rows.")

    # stratify so train/test keep the same class balance as the full set
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = build_stacked_model()
    print("Fitting stacked ensemble (RF + HistGB + ExtraTrees -> LogisticRegression)...")
    model.fit(Xtr, ytr)

    pred = model.predict(Xte)
    print("\n" + classification_report(yte, pred, digits=3))
    print(f"accuracy={accuracy_score(yte, pred):.4f}  "
          f"macro_f1={f1_score(yte, pred, average='macro'):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="KOI_Cumulative_model_ready.csv")
    args = ap.parse_args()
    main(args.input)

# Every architecture tried (flat models, two-stage cascades, voting, stacking)
# lands in the same 85-88% band, with CANDIDATE always the weakest class --
# that ceiling looks like it's coming from the data/labels, not the model.
# CANDIDATE vs. CONFIRMED partly depends on how much follow-up telescope time
# an object got, which isn't a column in this table and can't be engineered
# from what is. Datasets that claim 95%+ on this problem almost always include
# NASA's own fpflag columns, which are close enough to the label itself that
# using them is closer to leakage than to a real feature.