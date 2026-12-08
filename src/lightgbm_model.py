"""LightGBM: gradient boosted decision trees on calendar + lag features.

(The file is not called lightgbm.py on purpose: that name would hide the real
 lightgbm library when we write "import lightgbm".)

Steps:
1. Build features (features.py) for every hour.
2. Hyperparameter search: train on 2004-2015, evaluate on 2016 (validation),
   with early stopping to choose the number of trees.
3. Retrain the best setting on 2004-2016 and predict the test period once.

Run:  .venv\\Scripts\\python.exe src\\lightgbm_model.py      (about 1-2 minutes)
"""
import itertools

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from evaluation import (TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START,
                        metrics, print_metrics, save_predictions)
from features import make_features
from preprocess import ROOT, load_series

FIG_DIR = ROOT / "figures" / "models"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ---- data
s = load_series()
X = make_features(s)
data = X.assign(y=s).dropna()  # drops the first 14 days (lags not available yet)
X, y = data.drop(columns="y"), data["y"]

X_train, y_train = X[:TRAIN_END], y[:TRAIN_END]
X_val, y_val = X[VAL_START:VAL_END], y[VAL_START:VAL_END]
X_test, y_test = X[TEST_START:TEST_END], y[TEST_START:TEST_END]
print(f"features ({X.shape[1]}): {list(X.columns)}")
print(f"train {len(X_train)}, validation {len(X_val)}, test {len(X_test)} hours\n")

# ---- hyperparameter search on the validation year
FIXED = dict(n_estimators=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             random_state=42, verbose=-1)
GRID = {
    "num_leaves": [31, 63, 127],         # how complex one tree can be
    "learning_rate": [0.03, 0.1],         # how big a step each new tree takes
    "min_child_samples": [20, 100],       # minimum hours in a leaf (prevents overfitting)
}

rows = []
for values in itertools.product(*GRID.values()):
    params = dict(zip(GRID.keys(), values))
    model = lgb.LGBMRegressor(**params, **FIXED)
    model.fit(X_train, y_train, eval_X=(X_val,), eval_y=(y_val,), eval_metric="l1",
              callbacks=[lgb.early_stopping(100, verbose=False)])  # stop when validation stops improving
    m = metrics(y_val, model.predict(X_val))
    rows.append({**params, "best_iteration": model.best_iteration_,
                 **{k: round(v, 3) for k, v in m.items()}})
    print_metrics(str(params), m)

search = pd.DataFrame(rows).sort_values("MAE")
search.to_csv(ROOT / "results" / "lightgbm_param_search.csv", index=False)
best = search.iloc[0]
best_params = {k: int(best[k]) if k != "learning_rate" else float(best[k]) for k in GRID}
n_trees = int(best["best_iteration"])
print(f"\nbest on validation: {best_params}, trees = {n_trees}")

# ---- learning curve of the best setting (for the report: shows early stopping)
curve_model = lgb.LGBMRegressor(**best_params, **{**FIXED, "n_estimators": n_trees + 300})
curve_model.fit(X_train, y_train, eval_X=(X_train, X_val), eval_y=(y_train, y_val),
                eval_names=["train", "validation"], eval_metric="l1")
hist = curve_model.evals_result_
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hist["train"]["l1"], label="Train")
ax.plot(hist["validation"]["l1"], label="Validation")
ax.axvline(n_trees, color="black", ls="--", label=f"Early stopping ({n_trees} trees)")
ax.set(title="LightGBM learning curve", xlabel="Number of trees", ylabel="MAE (MW)", ylim=(0, 300))
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "lightgbm_learning_curve.png", dpi=150)
plt.close(fig)

# ---- final model: train on train + validation, predict test once
X_trval, y_trval = X[:VAL_END], y[:VAL_END]
final = lgb.LGBMRegressor(**best_params, **{**FIXED, "n_estimators": n_trees})
final.fit(X_trval, y_trval)
test_pred = final.predict(X_test)
print_metrics("LightGBM test", metrics(y_test, test_pred))
save_predictions("lightgbm", y_test, test_pred)

# ---- feature importance (gain = how much each feature reduced the error in total)
imp = pd.Series(final.booster_.feature_importance("gain"), index=X.columns)
imp = (imp / imp.sum() * 100).sort_values()
imp.round(2).sort_values(ascending=False).to_csv(ROOT / "results" / "lightgbm_feature_importance.csv",
                                                 header=["importance_percent"])
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(imp.index, imp.values)
ax.set(title="LightGBM feature importance (share of total gain)", xlabel="%")
fig.tight_layout()
fig.savefig(FIG_DIR / "lightgbm_feature_importance.png", dpi=150)
plt.close(fig)
print("\nfeature importance (%):")
print(imp.sort_values(ascending=False).round(1).to_string())
