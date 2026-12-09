from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


LEAKAGE_AND_META_COLS = [
    "build_id",
    "branch",
    "language",
    "timestamp",
    "exit_code",
    "error_count",
    "warning_count",
    "log_line_count",
]


def engineer_features(df):
    data = df.copy()
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["is_late_night"] = ((data["hour_of_commit"] > 22) | (data["hour_of_commit"] < 6)).astype(int)
    data["lines_change_ratio"] = data["lines_added"] / (data["lines_deleted"] + 1)
    data["large_diff"] = (data["files_changed"] > 10).astype(int)
    data["is_short_message"] = (data["commit_msg_length"] < 15).astype(int)
    data["branch_risk"] = data["branch"].map({"main": 0, "feature": 1, "hotfix": 2, "release": 1}).fillna(1).astype(int)
    data = pd.get_dummies(data, columns=["language"], prefix="lang")
    return data.drop(columns=LEAKAGE_AND_META_COLS, errors="ignore")


def preprocess_data(df, fit_scaler=False, scaler=None):
    engineered = engineer_features(df)

    y = None
    if "result" in engineered.columns:
        y = engineered["result"].astype(int)
        X = engineered.drop(columns=["result"])
    else:
        X = engineered

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    if fit_scaler:
        scaler = StandardScaler()
        X_scaled_array = scaler.fit_transform(X)
    else:
        if scaler is None:
            raise ValueError("A fitted scaler is required when fit_scaler=False.")
        if hasattr(scaler, "feature_names_in_"):
            X = X.reindex(columns=list(scaler.feature_names_in_), fill_value=0)
        X_scaled_array = scaler.transform(X)

    X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns, index=X.index)
    return X_scaled, y, scaler


def chronological_split_df(df, test_size=0.2):
    """Sort builds chronologically and split into past (train) and future (test) partitions."""
    if "timestamp" in df.columns:
        ordered = df.assign(_sort_ts=pd.to_datetime(df["timestamp"], errors="coerce"))
        ordered = ordered.sort_values("_sort_ts", kind="mergesort").drop(columns=["_sort_ts"]).reset_index(drop=True)
    elif "build_id" in df.columns:
        ordered = df.sort_values("build_id", kind="mergesort").reset_index(drop=True)
    else:
        ordered = df.reset_index(drop=True)

    split_idx = int(len(ordered) * (1 - test_size))
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def load_and_preprocess(csv_path, fit_scaler=True, scaler=None):
    df = pd.read_csv(csv_path)
    return preprocess_data(df, fit_scaler=fit_scaler, scaler=scaler)


def main():
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y, scaler = load_and_preprocess(data_dir / "builds.csv", fit_scaler=True)

    X.to_csv(data_dir / "features.csv", index=False)
    if y is not None:
        y.to_csv(data_dir / "target.csv", index=False)
    joblib.dump(scaler, models_dir / "scaler.pkl")

    print("Pre-build isolated features:")
    for feature in X.columns:
        print(f"- {feature}")


if __name__ == "__main__":
    main()
