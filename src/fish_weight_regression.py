"""Fish weight prediction: wrangling, EDA, encoding, splitting, CV and regression models.

Data: Fish Market dataset (https://www.kaggle.com/datasets/vipullrathod/fish-market).
Download `Fish.csv` and place it in ./data/ before running.
Columns: Species, Weight, Length1 (vertical), Length2 (diagonal), Length3 (cross), Height, Width.
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (train_test_split, KFold, cross_validate,
                                     GridSearchCV)
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
NUM = ["Length1", "Length2", "Length3", "Height", "Width"]
CAT = ["Species"]
TARGET = "Weight"


# ------------------------------------------------------------ 1. load + wrangle
def load_and_wrangle(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    report = {"rows_raw": len(df), "missing_values": int(df.isna().sum().sum()),
              "duplicate_rows": int(df.duplicated().sum())}
    df["Species"] = df["Species"].astype(str).str.strip()
    # physically impossible values: a fish cannot weigh 0 g
    report["rows_with_nonpositive_weight"] = int((df[TARGET] <= 0).sum())
    df = df[df[TARGET] > 0].dropna().drop_duplicates().reset_index(drop=True)
    report["rows_clean"] = len(df)
    report["species_counts"] = df["Species"].value_counts().to_dict()
    # outliers per numeric column (IQR rule): reported, not removed (real large fish)
    out = {}
    for c in NUM + [TARGET]:
        q1, q3 = df[c].quantile([.25, .75])
        iqr = q3 - q1
        out[c] = int(((df[c] < q1 - 1.5 * iqr) | (df[c] > q3 + 1.5 * iqr)).sum())
    report["iqr_outliers"] = out
    return df, report


# ------------------------------------------------------------ 2. EDA
def eda(df):
    df.describe().T.round(3).to_csv(RES / "summary_statistics.csv")
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    sns.histplot(df[TARGET], kde=True, ax=ax[0]); ax[0].set_title("Weight")
    sns.histplot(np.log1p(df[TARGET]), kde=True, ax=ax[1]); ax[1].set_title("log(1 + Weight)")
    plt.tight_layout(); plt.savefig(FIG / "weight_distribution.png", dpi=130); plt.close()

    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, y="Species", order=df["Species"].value_counts().index)
    plt.title("Samples per species"); plt.tight_layout()
    plt.savefig(FIG / "species_counts.png", dpi=130); plt.close()

    plt.figure(figsize=(8, 4.5))
    sns.boxplot(data=df, x="Species", y=TARGET); plt.xticks(rotation=25)
    plt.tight_layout(); plt.savefig(FIG / "weight_by_species.png", dpi=130); plt.close()

    plt.figure(figsize=(6.5, 5.5))
    corr = df[NUM + [TARGET]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation"); plt.tight_layout()
    plt.savefig(FIG / "correlation.png", dpi=130); plt.close()
    corr.round(3).to_csv(RES / "correlation.csv")

    g = sns.pairplot(df, vars=NUM + [TARGET], hue="Species", corner=True,
                     plot_kws={"s": 18})
    g.savefig(FIG / "pairplot.png", dpi=110); plt.close("all")

    # multicollinearity: variance inflation factors of the numeric features
    X = df[NUM].values
    vif = {}
    for i, c in enumerate(NUM):
        others = np.delete(X, i, axis=1)
        r2 = LinearRegression().fit(others, X[:, i]).score(others, X[:, i])
        vif[c] = round(1 / (1 - r2), 1) if r2 < 1 else np.inf
    pd.Series(vif, name="VIF").to_csv(RES / "vif.csv")
    print("VIF:", vif)


# ------------------------------------------------------------ 3. models
def prep(scale=True):
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


def models():
    def pipe(est, scale=True, poly=False, log=False):
        steps = [("prep", prep(scale))]
        if poly:
            steps.append(("poly", PolynomialFeatures(2, include_bias=False)))
        steps.append(("reg", est))
        p = Pipeline(steps)
        return TransformedTargetRegressor(p, func=np.log1p, inverse_func=np.expm1) if log else p

    m = {
        "Linear Regression": pipe(LinearRegression()),
        "Ridge": pipe(Ridge(alpha=1.0)),
        "Lasso": pipe(Lasso(alpha=0.1, max_iter=20000)),
        "Elastic Net": pipe(ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=20000)),
        "Polynomial (deg 2) Ridge": pipe(Ridge(alpha=1.0), poly=True),
        "k-Nearest Neighbours": pipe(KNeighborsRegressor()),
        "SVR (RBF)": pipe(SVR(C=100)),
        "Decision Tree": pipe(DecisionTreeRegressor(random_state=SEED), scale=False),
        "Random Forest": pipe(RandomForestRegressor(random_state=SEED), scale=False),
        "Gradient Boosting": pipe(GradientBoostingRegressor(random_state=SEED), scale=False),
        # same idea, with log-transformed target (weight grows roughly with size cubed)
        "Linear Regression (log target)": pipe(LinearRegression(), log=True),
        "Ridge (log target)": pipe(Ridge(alpha=1.0), log=True),
        "Polynomial Ridge (log target)": pipe(Ridge(alpha=1.0), poly=True, log=True),
    }
    return m


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "Fish.csv"
    if not path.exists():
        sys.exit(f"Dataset not found: {path}. Download Fish.csv from Kaggle into data/.")
    RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

    df, report = load_and_wrangle(path)
    print(report)
    pd.Series({k: str(v) for k, v in report.items()}).to_csv(
        RES / "wrangling_report.csv", header=["value"])
    eda(df)

    X, y = df[NUM + CAT], df[TARGET]
    # stratify by species so every species appears in both train and test
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=df["Species"])
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error",
               "mae": "neg_mean_absolute_error"}

    rows, fitted = [], {}
    for name, est in models().items():
        s = cross_validate(est, Xtr, ytr, cv=cv, scoring=scoring)
        est.fit(Xtr, ytr)
        p = est.predict(Xte)
        fitted[name] = est
        rows.append({"model": name,
                     "cv_r2": s["test_r2"].mean(), "cv_r2_std": s["test_r2"].std(),
                     "cv_rmse": -s["test_rmse"].mean(), "cv_mae": -s["test_mae"].mean(),
                     "test_r2": r2_score(yte, p), "test_rmse": rmse(yte, p),
                     "test_mae": mean_absolute_error(yte, p)})
    res = pd.DataFrame(rows).sort_values("cv_rmse")
    res.round(4).to_csv(RES / "model_comparison.csv", index=False)
    print(res.round(3).to_string(index=False))

    plt.figure(figsize=(8, 6))
    plt.barh(res["model"], res["cv_rmse"]); plt.gca().invert_yaxis()
    plt.xlabel("5-fold CV RMSE (g), lower is better")
    plt.tight_layout(); plt.savefig(FIG / "model_comparison.png", dpi=130); plt.close()

    # tuning: top models by CV RMSE
    grids = {
        "Random Forest": (fitted["Random Forest"],
                          {"reg__n_estimators": [100, 300],
                           "reg__max_depth": [None, 5, 10],
                           "reg__min_samples_leaf": [1, 2, 4]}),
        "Gradient Boosting": (fitted["Gradient Boosting"],
                              {"reg__n_estimators": [100, 300],
                               "reg__learning_rate": [0.05, 0.1],
                               "reg__max_depth": [2, 3]}),
        "Polynomial Ridge (log target)": (fitted["Polynomial Ridge (log target)"],
                                          {"regressor__reg__alpha": [0.01, 0.1, 1, 10, 100]}),
        "SVR (RBF)": (fitted["SVR (RBF)"],
                      {"reg__C": [10, 100, 1000], "reg__gamma": ["scale", 0.01, 0.1]}),
    }
    tuned, best = [], (None, None, np.inf)
    for name, (est, grid) in grids.items():
        gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error",
                          n_jobs=-1).fit(Xtr, ytr)
        p = gs.predict(Xte)
        tuned.append({"model": name, "best_params": gs.best_params_,
                      "cv_rmse": round(-gs.best_score_, 3),
                      "test_r2": round(r2_score(yte, p), 4),
                      "test_rmse": round(rmse(yte, p), 3),
                      "test_mae": round(mean_absolute_error(yte, p), 3)})
        if -gs.best_score_ < best[2]:
            best = (name, gs.best_estimator_, -gs.best_score_)
    pd.DataFrame(tuned).to_csv(RES / "tuned_models.csv", index=False)
    print(pd.DataFrame(tuned).to_string(index=False))

    name, model, _ = best
    pred = model.predict(Xte)
    with open(RES / "best_model.txt", "w") as f:
        f.write(f"Best tuned model (lowest CV RMSE): {name}\n"
                f"Test R2: {r2_score(yte, pred):.4f}\nTest RMSE: {rmse(yte, pred):.2f} g\n"
                f"Test MAE: {mean_absolute_error(yte, pred):.2f} g\n")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(yte, pred, s=22)
    lim = [0, max(yte.max(), pred.max()) * 1.05]
    ax[0].plot(lim, lim, "r--"); ax[0].set_xlabel("Actual weight (g)")
    ax[0].set_ylabel("Predicted weight (g)"); ax[0].set_title(f"{name}: actual vs predicted")
    ax[1].scatter(pred, yte - pred, s=22); ax[1].axhline(0, color="r", ls="--")
    ax[1].set_xlabel("Predicted weight (g)"); ax[1].set_ylabel("Residual (g)")
    ax[1].set_title("Residuals")
    plt.tight_layout(); plt.savefig(FIG / "best_model_diagnostics.png", dpi=130); plt.close()


if __name__ == "__main__":
    main()
