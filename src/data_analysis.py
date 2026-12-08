"""Data analysis: statistics and figures for the report.

Run:  .venv\\Scripts\\python.exe src\\data_analysis.py
Figures go to figures/data_analysis/, numbers to results/data_analysis_summary.txt
"""
import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

from preprocess import ROOT, load_series

FIG_DIR = ROOT / "figures" / "data_analysis"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
lines = []  # text summary written at the end


def log(text=""):
    print(text)
    lines.append(str(text))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)


s = load_series(verbose=True)
df = s.to_frame()
df["hour"] = df.index.hour
df["dayofweek"] = df.index.day_of_week
df["month"] = df.index.month
df["year"] = df.index.year
us_holidays = holidays.US(state="OH", years=range(2004, 2019))
df["is_holiday"] = [d in us_holidays for d in df.index.date]

# ---------------------------------------------------------------- statistics
log("=== Descriptive statistics (MW) ===")
log(s.describe().round(1).to_string())
log(f"skewness: {s.skew():.3f}   kurtosis: {s.kurt():.3f}")
log(f"period: {s.index.min()} -> {s.index.max()}  ({len(s)} hours)")
q1, q3 = s.quantile([0.25, 0.75])
iqr = q3 - q1
outliers = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
log(f"IQR outliers (1.5*IQR rule): {outliers} hours ({outliers / len(s):.2%})")

log("\n=== Mean consumption by hour of day ===")
by_hour = df.groupby("hour")["MW"].mean()
log(f"lowest hour: {by_hour.idxmin()}:00 ({by_hour.min():.0f} MW), "
    f"highest hour: {by_hour.idxmax()}:00 ({by_hour.max():.0f} MW)")

log("\n=== Mean consumption by day of week ===")
by_dow = df.groupby("dayofweek")["MW"].mean()
log(", ".join(f"{DAYS[i]}: {v:.0f}" for i, v in by_dow.items()))
weekday, weekend = by_dow[:5].mean(), by_dow[5:].mean()
log(f"weekend is {(1 - weekend / weekday):.1%} lower than weekdays")

log("\n=== Mean consumption by month ===")
by_month = df.groupby("month")["MW"].mean()
log(", ".join(f"{MONTHS[i - 1]}: {v:.0f}" for i, v in by_month.items()))

log("\n=== Holiday effect (daily mean, weekdays only) ===")
daily = df.resample("D").agg({"MW": "mean", "dayofweek": "first", "is_holiday": "first"})
wk = daily[daily["dayofweek"] < 5]
hol, norm = wk[wk["is_holiday"]]["MW"].mean(), wk[~wk["is_holiday"]]["MW"].mean()
log(f"holiday weekdays: {hol:.0f} MW, normal weekdays: {norm:.0f} MW "
    f"({(1 - hol / norm):.1%} lower)")

log("\n=== Yearly mean ===")
by_year = df[(df["year"] > 2004) & (df["year"] < 2018)].groupby("year")["MW"].mean()
log(", ".join(f"{y}: {v:.0f}" for y, v in by_year.items()))

log("\n=== Augmented Dickey-Fuller test (hourly series) ===")
adf = adfuller(s.values, maxlag=48, autolag=None, result_object=False)
log(f"ADF statistic: {adf[0]:.2f}, p-value: {adf[1]:.4g}, 1% critical value: {adf[4]['1%']:.2f}")
log("-> stationary (reject unit root)" if adf[1] < 0.05 else "-> non-stationary")

(RES_DIR / "data_analysis_summary.txt").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- figures
# 1) whole series: daily mean + 30-day rolling mean
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(daily.index, daily["MW"], lw=0.5, alpha=0.6, label="Daily mean")
ax.plot(daily.index, daily["MW"].rolling(30, center=True).mean(), lw=1.8, label="30-day rolling mean")
ax.set(title="Dayton hourly energy consumption (2004-2018)", ylabel="MW")
ax.legend()
save(fig, "01_full_series.png")

# 2) distribution
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(s, bins=80, kde=True, ax=ax)
ax.axvline(s.mean(), color="red", ls="--", label=f"mean = {s.mean():.0f}")
ax.axvline(s.median(), color="black", ls=":", label=f"median = {s.median():.0f}")
ax.set(title="Distribution of hourly consumption", xlabel="MW")
ax.legend()
save(fig, "02_distribution.png")

# 3) daily profile: weekday vs weekend
fig, ax = plt.subplots(figsize=(8, 4))
df["day_type"] = df["dayofweek"].map(lambda d: "Weekend" if d >= 5 else "Weekday")
sns.lineplot(data=df, x="hour", y="MW", hue="day_type", errorbar="sd", ax=ax)
ax.set(title="Average daily profile (shaded = 1 std)", xlabel="Hour of day", xticks=range(0, 24, 2))
save(fig, "03_hourly_profile.png")

# 4) day of week
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=daily, x="dayofweek", y="MW", ax=ax, showfliers=False)
ax.set(title="Daily mean consumption by day of week", xlabel="", xticks=range(7), xticklabels=DAYS)
save(fig, "04_day_of_week.png")

# 5) month
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=df, x="month", y="MW", ax=ax, showfliers=False)
ax.set(title="Hourly consumption by month", xlabel="", xticks=range(12), xticklabels=MONTHS)
save(fig, "05_month.png")

# 6) heatmap hour x month
pivot = df.pivot_table(index="hour", columns="month", values="MW", aggfunc="mean")
fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(pivot, cmap="viridis", ax=ax, cbar_kws={"label": "MW"}, xticklabels=MONTHS)
ax.set(title="Mean consumption by hour and month", xlabel="", ylabel="Hour of day")
save(fig, "06_heatmap_hour_month.png")

# 7) yearly mean
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(by_year.index, by_year.values)
ax.set(title="Yearly mean consumption (full years 2005-2017)", ylabel="MW",
       ylim=(by_year.min() * 0.9, by_year.max() * 1.03))
save(fig, "07_yearly_mean.png")

# 8) seasonal decomposition of daily means (yearly season)
dec = seasonal_decompose(daily["MW"], model="additive", period=365)
fig = dec.plot()
fig.set_size_inches(12, 8)
for line in fig.axes[3].lines:  # make residual dots small so the panel is readable
    line.set_markersize(1.5)
fig.suptitle("Seasonal decomposition of daily mean (period = 365 days)", y=1.0)
save(fig, "08_decomposition.png")

# 9) ACF / PACF of hourly series (1 week of lags)
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
plot_acf(s, lags=24 * 7, ax=axes[0])
plot_pacf(s, lags=24 * 3, ax=axes[1], method="ywm")
axes[0].set_title("Autocorrelation (lags up to 168 h = 1 week)")
axes[1].set_title("Partial autocorrelation (lags up to 72 h)")
for ax in axes:
    ax.set_xlabel("Lag (hours)")
save(fig, "09_acf_pacf.png")

# 10) one winter week vs one summer week
fig, ax = plt.subplots(figsize=(10, 4))
for start, label in [("2017-01-16", "Winter week (16-22 Jan 2017)"),
                     ("2017-07-17", "Summer week (17-23 Jul 2017)")]:
    week = s[start:pd.Timestamp(start) + pd.Timedelta(hours=167)]
    ax.plot(range(len(week)), week.values, label=label)
ax.set(title="Hourly consumption in a winter and a summer week", xlabel="Hours from Monday 00:00",
       ylabel="MW", xticks=range(0, 169, 24))
ax.legend()
save(fig, "10_winter_vs_summer_week.png")

print(f"\nfigures saved to {FIG_DIR}")
