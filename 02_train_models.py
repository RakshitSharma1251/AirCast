"""
Step 2 - Train + evaluate Persistence, Linear Regression, Random Forest, XGBoost (and optionally LSTM)
for every station at +1h / +6h / +24h. Saves everything the dashboard needs into ./artifacts/.

Run: python 02_train_models.py            (fast, no deep learning)
     python 02_train_models.py --lstm     (adds LSTM on every station; needs tensorflow)
"""
import re, sys, joblib, warnings, numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from common import *

warnings.filterwarnings("ignore")
OUT = Path("artifacts"); (OUT / "models").mkdir(parents=True, exist_ok=True)
USE_LSTM, MIN_ROWS, LOOKBACK = "--lstm" in sys.argv, 8000, 24


def lstm_predict(F, feat, med, ok, y, tr):
    import tensorflow as tf
    tf.random.set_seed(42)
    A = F[feat].fillna(med)
    cut = A.index[int(0.8 * len(A))]
    A = StandardScaler().fit(A[A.index < cut]).transform(A).astype("float32")
    pos = np.where(ok.values)[0]
    pos = pos[pos >= LOOKBACK]
    W = np.stack([A[p - LOOKBACK + 1:p + 1] for p in pos])
    yy = y[ok].iloc[-len(pos):]
    t = np.asarray(yy.index < yy.index[int(0.8 * len(yy))])
    mu, sd = yy[t].mean(), yy[t].std()
    m = tf.keras.Sequential([tf.keras.layers.Input(W.shape[1:]), tf.keras.layers.LSTM(64),
                             tf.keras.layers.Dropout(0.2), tf.keras.layers.Dense(1)])
    m.compile("adam", "mse")
    m.fit(W[t], ((yy[t] - mu) / sd).values, epochs=20, batch_size=256, validation_split=0.1, verbose=0,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    return pd.Series(m.predict(W[~t], verbose=0).ravel() * sd + mu, yy.index[~t])


def main():
    df = pd.read_csv("data/clean/aqi_hourly.csv", parse_dates=["timestamp"])
    res, preds, imps = [], [], []
    for st, _ in df.groupby("station"):
        d = station_frame(df, st)
        if d.aqi.notna().sum() < MIN_ROWS:
            print(f"skip {st}: only {d.aqi.notna().sum()} rows"); continue
        slug = re.sub(r"\W+", "_", st)
        for h in HORIZONS:
            X, y, tr, feat, med, ok, F = build_xy(d, h)
            yte, te = y[~tr], ~tr
            sc = StandardScaler().fit(X[tr])
            out = {"Persistence": X.loc[te, "aqi"].values}
            out["Linear Regression"] = LinearRegression().fit(sc.transform(X[tr]), y[tr]).predict(sc.transform(X[te]))
            out["Random Forest"] = RandomForestRegressor(150, max_depth=18, min_samples_leaf=3, n_jobs=-1,
                                                         random_state=42).fit(X[tr], y[tr]).predict(X[te])
            xgb = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                               colsample_bytree=0.8, n_jobs=-1, random_state=42).fit(X[tr], y[tr])
            out["XGBoost"] = xgb.predict(X[te])
            joblib.dump({"model": xgb, "features": feat, "median": med}, OUT / "models" / f"{slug}_{h}.joblib")
            imps += [dict(station=st, horizon=h, feature=f, importance=float(v)) for f, v in zip(feat, xgb.feature_importances_)]
            if USE_LSTM:
                try:
                    s = lstm_predict(F, feat, med, ok, d.aqi.shift(-h), tr)
                    out["LSTM"] = s.reindex(yte.index).values
                except Exception as e:
                    print("LSTM skipped:", e)
            for name, p in out.items():
                p = np.clip(p, 0, None); m = ~np.isnan(p)
                res.append(dict(station=st, horizon=h, model=name, MAE=mean_absolute_error(yte[m], p[m]),
                                RMSE=np.sqrt(mean_squared_error(yte[m], p[m])), R2=r2_score(yte[m], p[m])))
                preds.append(pd.DataFrame(dict(timestamp=yte.index + pd.Timedelta(hours=h), station=st, horizon=h,
                                               model=name, actual=yte.values, pred=p)))
                print(f"{st:32s} +{h:>2}h {name:18s} RMSE={res[-1]['RMSE']:7.2f} R2={res[-1]['R2']:.3f}")
    R = pd.DataFrame(res)
    base = R[R.model == "Persistence"].set_index(["station", "horizon"]).RMSE
    R["skill_vs_persistence_pct"] = [100 * (1 - r.RMSE / base[(r.station, r.horizon)]) for r in R.itertuples()]
    R.round(4).to_csv(OUT / "results.csv", index=False)
    pd.concat(preds).round(2).to_csv(OUT / "preds.csv.gz", index=False)
    pd.DataFrame(imps).to_csv(OUT / "importance.csv", index=False)
    print("\nDone. Now run: streamlit run app.py")


if __name__ == "__main__":
    main()
