"""Compare all models on the test period (2017-01-01 -> 2018-08-02).

Reads results/predictions/*.csv written by the model scripts and produces
the tables and figures for the Results and Discussion sections.

Run:  .venv\\Scripts\\python.exe src\\compare_models.py      (a few seconds)
Run it after baseline.py, sarima.py, lightgbm_model.py and lstm_model.py.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import PRED_DIR, metrics
from features import us_holidays
from preprocess import ROOT

FIG_DIR = ROOT / "figures" / "comparison"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# fixed name and colour per model: the same model has the same colour in every figure
MODELS = {
    "baseline_last_week": ("Baseline (last week)", "#c8c8c8"),
    "baseline_yesterday": ("Baseline (yesterday)", "#9c9c9c"),
    "sarima": ("SARIMA", "#257de0"),
    "lightgbm": ("LightGBM", "#f47230"),
    "lstm": ("LSTM", "#00b894"),
}
ACTUAL_COLOR = "#191919"
BASELINE = "baseline_yesterday"

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.edgecolor": "#999999", "axes.titleweight": "bold", "lines.linewidth": 1.6,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- load predictions
pred, actual = {}, None
for key in MODELS:
    path = PRED_DIR / f"{key}.csv"
    if not path.exists():
        print(f"missing {path.name} - run its script first; skipping")
        continue
    df = pd.read_csv(path, index_col="Datetime", parse_dates=True)
    pred[key] = df["predicted"]
    actual = df["actual"] if actual is None else actual
common = actual.index
for key in pred:
    common = common.intersection(pred[key].index)
actual = actual.loc[common]
pred = {k: v.loc[common] for k, v in pred.items()}
models = list(pred)
name = {k: MODELS[k][0] for k in models}
color = {k: MODELS[k][1] for k in models}
print(f"test period: {common[0]} -> {common[-1]} ({len(common)} hours), models: {models}\n")

# ---------------------------------------------------------------- 1) main comparison table
rows = []
for k in models:
    m = metrics(actual, pred[k])
    rows.append({"Model": name[k], **m})
table = pd.DataFrame(rows).set_index("Model")
base_mae = table.loc[name[BASELINE], "MAE"] if BASELINE in models else np.nan
table["MAE improvement vs baseline (%)"] = (1 - table["MAE"] / base_mae) * 100
table = table.sort_values("MAE", ascending=False).round(2)
table.to_csv(RES_DIR / "model_comparison.csv")
print("=== Test set results ===")
print(table.to_string(), "\n")
best = min(models, key=lambda k: table.loc[name[k], "MAE"])
print(f"best model: {name[best]}\n")

# ---------------------------------------------------------------- 2) error by day type
day_type = pd.Series("Weekday", index=common)
day_type[common.day_of_week >= 5] = "Weekend"
day_type[[d in us_holidays for d in common.date]] = "Holiday"
abs_err = pd.DataFrame({k: (actual - pred[k]).abs() for k in models})
by_type = abs_err.groupby(day_type).mean().loc[["Weekday", "Weekend", "Holiday"]]
by_type.columns = [name[k] for k in models]
by_type.round(1).to_csv(RES_DIR / "error_by_day_type.csv")
print("=== MAE by day type (MW) ===")
print(by_type.round(1).to_string(), "\n")

# ---------------------------------------------------------------- 3) worst days of the two best models
top_two = sorted(models, key=lambda k: table.loc[name[k], "MAE"])[:2]
for k in top_two:
    daily_mae = abs_err[k].groupby(common.normalize()).mean()
    worst = daily_mae.sort_values(ascending=False).head(10).to_frame("daily MAE (MW)")
    worst["day"] = worst.index.day_name()
    worst["holiday"] = [us_holidays.get(d.date(), "") for d in worst.index]
    worst["mean actual (MW)"] = [actual[d.strftime("%Y-%m-%d")].mean() for d in worst.index]
    worst.index = worst.index.date
    worst.round(1).to_csv(RES_DIR / f"worst_days_{k}.csv", index_label="date")
    print(f"=== 10 worst days of {name[k]} ===")
    print(worst.round(1).to_string(), "\n")

# ---------------------------------------------------------------- figures
# A) MAE and MAPE bars (two separate panels, not two axes on one chart)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
order = table.index[::-1]  # best on top
key_of = {v: k for k, v in name.items()}
for ax, col, unit in [(axes[0], "MAE", "MW"), (axes[1], "MAPE", "%")]:
    vals = table.loc[order, col]
    ax.barh(order, vals, color=[color[key_of[m]] for m in order], height=0.6)
    for y, v in enumerate(vals):
        ax.text(v, y, f" {v:.1f}" if unit == "MW" else f" {v:.2f}%", va="center", fontsize=9)
    ax.set(title=f"{col} on test set ({unit}, lower is better)", xlim=(0, vals.max() * 1.18))
    ax.grid(axis="y", visible=False)
axes[1].set_yticklabels([])
save(fig, "01_metrics_bar.png")

# B) actual vs forecasts in a winter and a summer week
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharey=True)
for ax, start, title in [(axes[0], "2018-01-15", "Winter week: 15-21 January 2018"),
                         (axes[1], "2017-07-17", "Summer week: 17-23 July 2017")]:
    sl = slice(start, pd.Timestamp(start) + pd.Timedelta(hours=167))
    ax.plot(actual[sl], color=ACTUAL_COLOR, lw=2.4, label="Actual")
    for k in models:
        if not k.startswith("baseline"):
            ax.plot(pred[k][sl], color=color[k], label=name[k])
    ax.set(title=title, ylabel="MW")
axes[0].legend(ncol=4, loc="upper right", frameon=False)
save(fig, "02_forecast_weeks.png")

# C) MAE by hour of day
fig, ax = plt.subplots(figsize=(9, 4))
for k in models:
    ax.plot(abs_err[k].groupby(common.hour).mean(), color=color[k], label=name[k], marker="o", ms=3)
ax.set(title="MAE by hour of day", xlabel="Hour of day", ylabel="MAE (MW)", xticks=range(0, 24, 2))
ax.legend(frameon=False, ncol=2)
save(fig, "03_error_by_hour.png")

# D) MAE by month
fig, ax = plt.subplots(figsize=(9, 4))
for k in models:
    ax.plot(abs_err[k].groupby(common.month).mean(), color=color[k], label=name[k], marker="o", ms=3)
ax.set(title="MAE by month (test period)", xlabel="", ylabel="MAE (MW)", xticks=range(1, 13),
       xticklabels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
ax.legend(frameon=False, ncol=2)
save(fig, "04_error_by_month.png")

# E) MAE by day type (grouped bars)
fig, ax = plt.subplots(figsize=(9, 4))
width = 0.8 / len(models)
for i, k in enumerate(models):
    x = np.arange(3) + (i - (len(models) - 1) / 2) * width
    ax.bar(x, by_type[name[k]], width=width * 0.92, color=color[k], label=name[k])
ax.set(title="MAE on weekdays, weekends and holidays", ylabel="MAE (MW)", xticks=range(3),
       ylim=(0, by_type.values.max() * 1.35),  # room for the legend above the bars
       xticklabels=[f"{t}\n({(day_type == t).sum() // 24} days)" for t in by_type.index])
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, ncol=3, fontsize=9)
save(fig, "05_error_by_day_type.png")

# F) distribution of errors (actual - predicted)
fig, ax = plt.subplots(figsize=(9, 4))
bins = np.linspace(-800, 800, 81)
for k in models:
    if not k.startswith("baseline") or k == BASELINE:
        ax.hist(actual - pred[k], bins=bins, histtype="step", lw=1.8, color=color[k], label=name[k])
ax.axvline(0, color="#666666", lw=1)
ax.set(title="Distribution of forecast errors (actual - predicted)", xlabel="Error (MW)", ylabel="Hours")
ax.legend(frameon=False)
save(fig, "06_error_distribution.png")

# G) actual vs predicted scatter for the best model
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.scatter(actual, pred[best], s=3, alpha=0.25, color=color[best])
lims = [actual.min() * 0.95, actual.max() * 1.03]
ax.plot(lims, lims, color=ACTUAL_COLOR, lw=1, ls="--", label="Perfect forecast")
ax.set(title=f"{name[best]}: actual vs predicted", xlabel="Actual (MW)", ylabel="Predicted (MW)",
       xlim=lims, ylim=lims)
ax.legend(frameon=False, loc="upper left")
save(fig, "07_actual_vs_predicted_best.png")

print(f"tables saved to {RES_DIR}, figures saved to {FIG_DIR}")
