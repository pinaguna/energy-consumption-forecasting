"""LSTM: a recurrent neural network that reads the last 7 days hour by hour
and outputs all 24 hours of the next day at once.

Input of one sample (forecast made at midnight before day D):
- sequence: the 168 hours of days D-7 ... D-1, each hour described by
  [scaled consumption, sin(hour), cos(hour), day-off flag (weekend or holiday)]
- target-day info: day of week (one-hot), holiday flag, sin/cos of day of year
Output: 24 scaled values = consumption of day D.

Training: Adam optimizer, MSE loss, early stopping on the validation year (2016),
a small search over hidden size and number of layers. The best setting is
retrained on 2004-2016 for the same number of epochs and predicts the test period once.

Run:  .venv\\Scripts\\python.exe src\\lstm_model.py      (about 10-15 minutes on CPU)
"""
import copy
import itertools
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation import TEST_END, TEST_START, TRAIN_END, VAL_END, VAL_START, metrics, print_metrics, save_predictions
from features import us_holidays
from preprocess import ROOT, load_series

SEED = 42
LOOKBACK_DAYS = 7
BATCH_SIZE = 64
MAX_EPOCHS = 60
PATIENCE = 8  # early stopping: stop after 8 epochs without validation improvement
LEARNING_RATE = 1e-3
DROPOUT = 0.2
GRID = {"hidden_size": [32, 64], "num_layers": [1, 2]}

FIG_DIR = ROOT / "figures" / "models"
FIG_DIR.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(max(1, torch.get_num_threads()))

# ------------------------------------------------------------------ data
s = load_series()
s = s["2004-10-02 00:00":TEST_END]       # keep only complete days
days = s.index.normalize().unique()
n_days = len(days)
values = s.values.reshape(n_days, 24)   # one row per day, one column per hour

# scaling: mean and std from the TRAINING period only (otherwise test information leaks in)
mu, sigma = s[:TRAIN_END].mean(), s[:TRAIN_END].std()
scaled = (values - mu) / sigma

# per-hour input features
hour = np.arange(24)
hour_sin = np.tile(np.sin(2 * np.pi * hour / 24), (n_days, 1))
hour_cos = np.tile(np.cos(2 * np.pi * hour / 24), (n_days, 1))
is_holiday = np.array([d.date() in us_holidays for d in days], dtype=float)
day_off = ((days.day_of_week >= 5) | is_holiday.astype(bool)).astype(float)
day_off = np.repeat(day_off[:, None], 24, axis=1)
hourly = np.stack([scaled, hour_sin, hour_cos, day_off], axis=-1)   # (days, 24, 4)

# target-day features
dow_onehot = np.eye(7)[days.day_of_week]
doy = days.day_of_year.values
static = np.column_stack([dow_onehot, is_holiday,
                          np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)])  # (days, 10)

# build one sample per target day
idx = np.arange(LOOKBACK_DAYS, n_days)
X_seq = np.stack([hourly[i - LOOKBACK_DAYS:i].reshape(-1, hourly.shape[-1]) for i in idx])  # (n, 168, 4)
X_static = static[idx]
Y = scaled[idx]
target_days = days[idx]


def part(start, end):
    m = (target_days >= pd.Timestamp(start).normalize()) & (target_days <= pd.Timestamp(end).normalize())
    return [torch.tensor(a[m], dtype=torch.float32) for a in (X_seq, X_static, Y)], target_days[m]


(train_t, _), (val_t, _), (test_t, test_days) = part(days[0], TRAIN_END), part(VAL_START, VAL_END), part(TEST_START, TEST_END)
trval_t, _ = part(days[0], VAL_END)
print(f"samples (days): train {len(train_t[0])}, validation {len(val_t[0])}, test {len(test_t[0])}")
print(f"one input sequence: {tuple(X_seq.shape[1:])} (hours x features), target-day features: {X_static.shape[1]}\n")


# ------------------------------------------------------------------ model
class DayAheadLSTM(nn.Module):
    def __init__(self, n_features, n_static, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True,
                            dropout=DROPOUT if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + n_static, 64), nn.ReLU(), nn.Dropout(DROPOUT), nn.Linear(64, 24))

    def forward(self, seq, stat):
        _, (h, _) = self.lstm(seq)              # h[-1] = summary of the 168 hours
        return self.head(torch.cat([h[-1], stat], dim=1))


def predict(model, tensors):
    model.eval()
    with torch.no_grad():
        return model(tensors[0], tensors[1]).numpy()


def to_mw(a):
    return a * sigma + mu


def train(params, train_data, val_data=None, epochs=MAX_EPOCHS):
    """Train with Adam + MSE. If val_data is given, use early stopping and keep the best weights."""
    torch.manual_seed(SEED)
    model = DayAheadLSTM(X_seq.shape[-1], X_static.shape[1], **params)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(*train_data), batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    history, best, best_state, best_epoch, wait = [], np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for seq, stat, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(seq, stat), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        row = {"epoch": epoch, "train_loss": total / len(train_data[0])}
        if val_data is not None:
            val_pred = predict(model, val_data)
            row["val_loss"] = float(np.mean((val_pred - val_data[2].numpy()) ** 2))
            if row["val_loss"] < best:
                best, best_state, best_epoch, wait = row["val_loss"], copy.deepcopy(model.state_dict()), epoch, 0
            else:
                wait += 1
        history.append(row)
        if val_data is not None and wait >= PATIENCE:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_epoch


# ------------------------------------------------------------------ hyperparameter search
rows, histories = [], {}
for values_ in itertools.product(*GRID.values()):
    params = dict(zip(GRID.keys(), values_))
    t0 = time.time()
    model, hist, best_epoch = train(params, train_t, val_t)
    m = metrics(to_mw(val_t[2].numpy()).ravel(), to_mw(predict(model, val_t)).ravel())
    rows.append({**params, "best_epoch": best_epoch, **{k: round(v, 3) for k, v in m.items()},
                 "seconds": round(time.time() - t0)})
    histories[str(params)] = hist
    print_metrics(str(params), m)

search = pd.DataFrame(rows).sort_values("MAE")
search.to_csv(ROOT / "results" / "lstm_param_search.csv", index=False)
best = search.iloc[0]
best_params = {k: int(best[k]) for k in GRID}
best_epoch = int(best["best_epoch"])
print(f"\nbest on validation: {best_params}, epochs = {best_epoch}")

# training curve of the best setting
hist = histories[str(best_params)]
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hist["epoch"], hist["train_loss"], label="Train")
ax.plot(hist["epoch"], hist["val_loss"], label="Validation")
ax.axvline(best_epoch, color="black", ls="--", label=f"Best epoch ({best_epoch})")
ax.set(title=f"LSTM training curve {best_params}", xlabel="Epoch", ylabel="MSE (scaled)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "lstm_training_curve.png", dpi=150)
plt.close(fig)

# ------------------------------------------------------------------ final model and test
final, _, _ = train(best_params, trval_t, epochs=best_epoch)
test_pred = to_mw(predict(final, test_t)).ravel()
test_index = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in test_days for h in range(24)])
y_test = s.reindex(test_index)
print_metrics("LSTM test", metrics(y_test, test_pred))
save_predictions("lstm", y_test, test_pred)
