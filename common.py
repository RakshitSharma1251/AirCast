"""Shared helpers for AirCast: feature engineering + CPCB National AQI categories (hourly AQI)."""
import numpy as np, pandas as pd

HORIZONS = [1, 6, 24]
BANDS = [(50, "Good", "#2ecc71"), (100, "Satisfactory", "#a3d977"), (200, "Moderate", "#f4d03f"),
         (300, "Poor", "#f39c5a"), (400, "Very Poor", "#e74c3c"), (1e9, "Severe", "#8e1b1b")]
ORDER = [b[1] for b in BANDS]
COLORS = {b[1]: b[2] for b in BANDS}
EDGES = [-np.inf, 50, 100, 200, 300, 400, np.inf]


def category(v):
    for hi, name, _ in BANDS:
        if v <= hi:
            return name


def station_frame(df, station):
    """One station -> strict hourly index, short gaps interpolated."""
    d = df[df.station == station].drop(columns="station").set_index("timestamp").sort_index()
    d = d[~d.index.duplicated()].asfreq("h")
    d["aqi"] = d.aqi.interpolate(limit=6)
    return d


def features(d):
    f = d.copy()
    for k in (1, 2, 3, 6, 12, 24, 48):
        f[f"aqi_lag{k}"] = d.aqi.shift(k)
    f["aqi_r6"] = d.aqi.rolling(6, min_periods=3).mean()
    f["aqi_r24"] = d.aqi.rolling(24, min_periods=12).mean()
    f["aqi_s24"] = d.aqi.rolling(24, min_periods=12).std()
    f["hr_sin"] = np.sin(2 * np.pi * d.index.hour / 24)
    f["hr_cos"] = np.cos(2 * np.pi * d.index.hour / 24)
    f["dow"] = d.index.dayofweek
    f["month"] = d.index.month
    return f


def build_xy(d, h):
    """Supervised table: features at time t -> AQI at t+h. Chronological 80/20 split."""
    F = features(d)
    y = d.aqi.shift(-h)
    ok = y.notna() & F.aqi.notna() & F.aqi_lag24.notna()
    feat = [c for c in F.columns if F[c].notna().mean() > 0.5]
    X, yy = F.loc[ok, feat], y[ok]
    tr = np.asarray(X.index < X.index[int(0.8 * len(X))])
    med = X[tr].median()
    return X.fillna(med), yy, tr, feat, med, ok, F
