"""AirCast - Air Quality Forecasting Lab (Streamlit). Run: streamlit run app.py"""
import re, joblib, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, accuracy_score, f1_score, confusion_matrix, classification_report, mean_squared_error
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from common import *

st.set_page_config(page_title="AirCast", page_icon=None, layout="wide")
import plotly.io as pio
pio.templates["aero"] = go.layout.Template(pio.templates["plotly_white"])
pio.templates["aero"].layout.update(
    colorway=["#0ea5e9", "#22c55e", "#f59e0b", "#14b8a6", "#84cc16", "#ef4444", "#8b5cf6"],
    font=dict(family="Nunito, Segoe UI, Arial", color="#0f3d3e"),
    paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)",
    xaxis=dict(gridcolor="rgba(20,184,166,.15)"), yaxis=dict(gridcolor="rgba(20,184,166,.15)"))
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap');
html, body, [class*="css"], .stApp {font-family:'Nunito','Segoe UI',Arial,sans-serif; color:#0f3d3e}
.stApp {background:
  radial-gradient(circle at 12% 8%, rgba(125,211,252,.55) 0, transparent 38%),
  radial-gradient(circle at 92% 14%, rgba(110,231,183,.55) 0, transparent 40%),
  radial-gradient(circle at 70% 95%, rgba(190,242,100,.35) 0, transparent 40%),
  linear-gradient(180deg,#e6f8ff 0%,#e8fbf1 60%,#f4fff0 100%)}
header[data-testid="stHeader"] {background:transparent}
[data-testid="stSidebar"] {background:linear-gradient(180deg,rgba(186,235,255,.9),rgba(187,247,208,.9));
  border-right:1px solid rgba(255,255,255,.8); box-shadow:4px 0 24px rgba(20,184,166,.18)}
[data-testid="stSidebar"] [role="radiogroup"] label {background:rgba(255,255,255,.55); border:1px solid rgba(255,255,255,.9);
  border-radius:14px; padding:6px 12px; margin-bottom:6px; transition:all .15s}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(255,255,255,.95); transform:translateX(3px)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(180deg,#67e8f9,#4ade80);
  box-shadow:0 4px 14px rgba(20,184,166,.35), inset 0 1px 0 rgba(255,255,255,.8); font-weight:800}
.brand {font-size:1.7rem; font-weight:800; letter-spacing:-.5px; background:linear-gradient(90deg,#0284c7,#16a34a);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:2px}
.hero {position:relative; overflow:hidden; border-radius:28px; padding:26px 34px; margin:0 0 20px;
  background:linear-gradient(120deg,#38bdf8 0%,#2dd4bf 55%,#4ade80 100%); color:#fff;
  box-shadow:0 16px 36px rgba(20,184,166,.32), inset 0 2px 0 rgba(255,255,255,.65)}
.hero::after {content:""; position:absolute; left:0; right:0; top:0; height:48%;
  background:linear-gradient(180deg,rgba(255,255,255,.38),rgba(255,255,255,0)); border-radius:28px 28px 60% 60%/28px 28px 24px 24px}
.hero .b1,.hero .b2 {position:absolute; border-radius:50%; background:radial-gradient(circle at 30% 28%,rgba(255,255,255,.85),rgba(255,255,255,.12) 62%)}
.hero .b1 {width:120px; height:120px; right:60px; top:-30px} .hero .b2 {width:70px; height:70px; right:210px; bottom:-18px}
.hero h1 {position:relative; z-index:1; color:#fff; margin:0; font-size:2.1rem; text-shadow:0 2px 8px rgba(0,80,80,.25)}
.hero p {position:relative; z-index:1; margin:6px 0 0; opacity:.96; font-weight:600}
[data-testid="stMetric"] {background:linear-gradient(180deg,rgba(255,255,255,.95),rgba(217,250,238,.8));
  border:1px solid rgba(255,255,255,.95); padding:14px 18px; border-radius:20px;
  box-shadow:0 10px 26px rgba(20,184,166,.16), inset 0 1px 0 #fff}
[data-testid="stMetricValue"] {color:#0b7a63; font-weight:800}
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {background:rgba(255,255,255,.72); border:1px solid rgba(255,255,255,.95);
  border-radius:20px; padding:8px; box-shadow:0 10px 26px rgba(20,184,166,.12)}
.stTabs [data-baseweb="tab-list"] {gap:8px}
.stTabs button[data-baseweb="tab"] {background:rgba(255,255,255,.7); border-radius:999px; padding:8px 18px; border:1px solid rgba(255,255,255,.95)}
.stTabs button[aria-selected="true"] {background:linear-gradient(180deg,#67e8f9,#4ade80); color:#05423a; font-weight:800;
  box-shadow:0 4px 14px rgba(20,184,166,.3), inset 0 1px 0 rgba(255,255,255,.8)}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none}
.stButton>button, .stDownloadButton>button {border:none; border-radius:999px; color:#fff; font-weight:800; padding:8px 22px;
  background:linear-gradient(180deg,#38bdf8,#22c55e); box-shadow:0 6px 16px rgba(20,184,166,.35), inset 0 1px 0 rgba(255,255,255,.6)}
h2, h3 {color:#0b5d57; font-weight:800; letter-spacing:-.3px}
.card {border-radius:22px; padding:18px; text-align:center; color:#0f2f2e; font-weight:700;
  box-shadow:0 12px 28px rgba(20,184,166,.25), inset 0 2px 0 rgba(255,255,255,.7); border:1px solid rgba(255,255,255,.85)}
.card h1 {margin:0; font-size:2.6rem; color:#0f2f2e}
</style>""", unsafe_allow_html=True)


def hero(title, sub=""):
    st.markdown(f"<div class='hero'><div class='b1'></div><div class='b2'></div><h1>{title}</h1><p>{sub}</p></div>", unsafe_allow_html=True)

T = "aero"
A = Path("artifacts")
if not (A / "results.csv").exists() or not Path("data/clean/aqi_hourly.csv").exists():
    st.error("Run `python 01_extract_data.py` and then `python 02_train_models.py` first.")
    st.stop()


@st.cache_data
def load():
    df = pd.read_csv("data/clean/aqi_hourly.csv", parse_dates=["timestamp"])
    return (df, pd.read_csv(A / "results.csv"), pd.read_csv(A / "preds.csv.gz", parse_dates=["timestamp"]),
            pd.read_csv(A / "importance.csv"))


@st.cache_data
def frame(s):
    return station_frame(DF, s)


DF, RES, PRED, IMP = load()
st.sidebar.markdown("<div class='brand'>AirCast</div>", unsafe_allow_html=True)
S = st.sidebar.selectbox("Monitoring station", sorted(RES.station.unique()))
PAGE = st.sidebar.radio("Navigate", ["Overview", "Data Explorer", "Regression Lab", "Live Forecast",
                                     "Syllabus Labs", "Research Summary"])
st.sidebar.caption("Data: CPCB hourly AQI, 9 stations, 2017-2023")
D = frame(S)
pm = D.aqi.dropna()
r = RES[RES.station == S]

# ------------------------------------------------------------------ Overview
if PAGE == "Overview":
    hero("AirCast", "Short-term air quality forecasting with machine learning and deep learning")
    st.caption(f"{S} · comparing Linear Regression, Random Forest, XGBoost" + (", LSTM" if "LSTM" in set(r.model) else "") + " at +1h, +6h and +24h")
    cat = pm.map(category)
    c = st.columns(4)
    c[0].metric("Hourly records", f"{len(pm):,}")
    c[1].metric("Period", f"{pm.index.min():%b %Y} – {pm.index.max():%b %Y}")
    c[2].metric("Mean AQI", f"{pm.mean():.1f} AQI points")
    c[3].metric("Hours Poor or worse", f"{(pm > 200).mean() * 100:.1f}%")
    a, b = st.columns([1, 2])
    cnt = cat.value_counts().reindex(ORDER).dropna()
    a.plotly_chart(px.pie(values=cnt.values, names=cnt.index, hole=.55, color=cnt.index, color_discrete_map=COLORS,
                          template=T, title="Time spent in each CPCB category").update_layout(height=380), width="stretch")
    mm = pm.resample("MS").mean()
    b.plotly_chart(px.area(mm, template=T, title="Monthly mean AQI (seasonality: winter smog is obvious)",
                           labels={"value": "AQI points", "timestamp": ""}).update_layout(showlegend=False, height=380), width="stretch")
    best = r[r.model != "Persistence"].sort_values("R2").groupby("horizon").tail(1).sort_values("horizon")
    st.subheader("Best model per horizon")
    cols = st.columns(len(best))
    for col, row in zip(cols, best.itertuples()):
        col.metric(f"+{row.horizon}h ahead — {row.model}", f"R² {row.R2:.3f}", f"RMSE {row.RMSE:.1f} AQI points", delta_color="off")

# ------------------------------------------------------------------ Data explorer (Unit I)
elif PAGE == "Data Explorer":
    hero("Data Explorer")
    st.caption("Unit I — data preparation, preprocessing and exploratory analysis")
    rng = st.date_input("Date range", (pm.index.max().date() - dt.timedelta(days=90), pm.index.max().date()),
                        min_value=pm.index.min().date(), max_value=pm.index.max().date())
    if len(rng) < 2:
        st.info("Select an end date.")
        st.stop()
    seg = D.loc[str(rng[0]):str(rng[1])]
    fig = go.Figure()
    fig.add_scatter(x=seg.index, y=seg.aqi, name="Hourly", line=dict(width=1, color="#38bdf8"))
    fig.add_scatter(x=seg.index, y=seg.aqi.rolling(24, min_periods=6).mean(), name="24h mean", line=dict(width=3, color="#16a34a"))
    st.plotly_chart(fig.update_layout(template=T, height=380, yaxis_title="AQI"), width="stretch")
    a, b = st.columns(2)
    g = D.aqi.groupby([D.index.hour, D.index.month]).mean().unstack()
    a.plotly_chart(px.imshow(g, aspect="auto", color_continuous_scale="YlGnBu", template=T,
                             labels=dict(x="Month", y="Hour of day", color="AQI"), title="Hour × month pattern"), width="stretch")
    lags = list(range(1, 73))
    acf = [pm.autocorr(k) for k in lags]
    b.plotly_chart(px.bar(x=lags, y=acf, template=T, title="Autocorrelation of AQI (why lag features work)",
                          labels=dict(x="Lag (hours)", y="Correlation")), width="stretch")
    a, b = st.columns(2)
    logy = a.toggle("Log y-axis", value=False)
    a.plotly_chart(px.histogram(pm, nbins=80, template=T, log_y=logy, title="AQI distribution (right-skewed)").update_layout(showlegend=False), width="stretch")
    miss = (D.aqi.isna().groupby(D.index.year).mean() * 100).round(1)
    b.plotly_chart(px.bar(miss, template=T, title="Missing hours per year (%)").update_layout(showlegend=False), width="stretch")
    with st.expander("Preprocessing pipeline used"):
        st.markdown("1. wide station-day table reshaped to an hourly series  2. impossible values removed (AQI < 1 or > 500)  "
                    "3. gaps ≤ 6 h interpolated  4. lag/rolling/cyclic-time features  5. median imputation fitted on **train only**  "
                    "6. strict chronological 80/20 split (no leakage)")

# ------------------------------------------------------------------ Regression lab (Unit II, VI)
elif PAGE == "Regression Lab":
    hero("Regression Lab — how far ahead can we trust the forecast?")
    t1, t2, t3, t4, t5 = st.tabs(["Scoreboard", "Horizon degradation", "Actual vs predicted", "Residuals", "Feature importance"])
    with t1:
        met = st.radio("Metric", ["RMSE", "MAE", "R2", "skill_vs_persistence_pct"], horizontal=True)
        pv = r.pivot(index="model", columns="horizon", values=met)
        st.plotly_chart(px.imshow(pv, text_auto=".2f", aspect="auto", template=T,
                                  color_continuous_scale="Tealgrn" if met in ("R2", "skill_vs_persistence_pct") else "YlGnBu",
                                  labels=dict(x="Horizon (h)", y="")), width="stretch")
        st.dataframe(r.drop(columns="station").round(3), width="stretch", hide_index=True)
    with t2:
        thr = st.slider("Reliability threshold (R²)", 0.0, 0.95, 0.5, 0.05)
        a, b = st.columns(2)
        a.plotly_chart(px.line(r, x="horizon", y="RMSE", color="model", markers=True, template=T, title="Error grows with horizon").update_xaxes(tickvals=HORIZONS), width="stretch")
        b.plotly_chart(px.line(r, x="horizon", y="R2", color="model", markers=True, template=T, title="R² decays with horizon")
                       .add_hline(y=thr, line_dash="dash").update_xaxes(tickvals=HORIZONS), width="stretch")
        ok = r[(r.model != "Persistence") & (r.R2 >= thr)]
        if ok.empty:
            st.warning(f"No model reaches R² ≥ {thr} at any tested horizon.")
        else:
            h = ok.horizon.max()
            st.success(f"**Reliable horizon:** {ok[ok.horizon == h].sort_values('R2').iloc[-1].model} keeps R² ≥ {thr} up to **+{h} h** at {S}.")
    p = PRED[PRED.station == S]
    hsel = st.sidebar.selectbox("Horizon for plots (h)", HORIZONS, index=1) if PAGE == "Regression Lab" else 6
    ph = p[p.horizon == hsel]
    with t3:
        models = st.multiselect("Models", sorted(ph.model.unique()), default=["XGBoost", "Random Forest"])
        days = st.slider("Days to show (from end of test set)", 3, 60, 14)
        end = ph.timestamp.max()
        w = ph[ph.timestamp > end - pd.Timedelta(days=days)]
        fig = go.Figure()
        a_ = w[w.model == "XGBoost"] if "XGBoost" in set(w.model) else w
        fig.add_scatter(x=a_.timestamp, y=a_.actual, name="Actual", line=dict(color="#0f3d3e", width=3))
        for m in models:
            q = w[w.model == m]
            fig.add_scatter(x=q.timestamp, y=q.pred, name=m, line=dict(width=1.8))
        st.plotly_chart(fig.update_layout(template=T, height=450, title=f"+{hsel} h ahead forecast", yaxis_title="AQI"), width="stretch")
    with t4:
        m = st.selectbox("Model", sorted(ph.model.unique()), index=sorted(ph.model.unique()).index("XGBoost") if "XGBoost" in set(ph.model) else 0)
        q = ph[ph.model == m].assign(res=lambda x: x.pred - x.actual)
        a, b = st.columns(2)
        a.plotly_chart(px.density_heatmap(q.sample(min(len(q), 8000), random_state=0), x="actual", y="pred", nbinsx=60, nbinsy=60, template=T,
                                          title="Predicted vs actual (diagonal = perfect)", color_continuous_scale="Tealgrn"), width="stretch")
        b.plotly_chart(px.histogram(q, x="res", nbins=80, template=T, title="Residual distribution").update_layout(showlegend=False), width="stretch")
        byh = q.groupby(q.timestamp.dt.hour).res.apply(lambda s: np.sqrt((s ** 2).mean()))
        st.plotly_chart(px.bar(byh, template=T, title="RMSE by hour of day — when does the model struggle?").update_layout(showlegend=False), width="stretch")
        spikes = q[q.actual > 300]
        if len(spikes):
            st.info(f"On **very poor/severe** hours (>300 AQI, n={len(spikes)}) the mean bias is {spikes.res.mean():+.1f} AQI points — "
                    "models typically under-predict extreme spikes.")
    with t5:
        im = IMP[(IMP.station == S) & (IMP.horizon == hsel)].nlargest(15, "importance").iloc[::-1]
        st.plotly_chart(px.bar(im, x="importance", y="feature", orientation="h", template=T, title=f"XGBoost feature importance (+{hsel} h)"), width="stretch")

# ------------------------------------------------------------------ Live forecast
elif PAGE == "Live Forecast":
    hero("Forecast Simulator")
    st.caption("Pick any moment in the data; XGBoost predicts AQI at +1 h, +6 h, +24 h using only information available at that moment.")
    slug = re.sub(r"\W+", "_", S)
    F = features(D)
    valid = F.index[F.aqi.notna() & F.aqi_lag24.notna()]
    origin = st.slider("Forecast origin", valid[-24 * 120].to_pydatetime(), valid[-25].to_pydatetime(), valid[-24 * 3].to_pydatetime(),
                       step=dt.timedelta(hours=1), format="DD MMM YYYY HH:mm")
    origin = pd.Timestamp(origin)
    cols, fut = st.columns(3), {}
    for c, h in zip(cols, HORIZONS):
        bundle = joblib.load(A / "models" / f"{slug}_{h}.joblib")
        x = F.loc[[origin], bundle["features"]].fillna(bundle["median"])
        v = float(max(bundle["model"].predict(x)[0], 0))
        fut[h] = v
        actual = D.aqi.get(origin + pd.Timedelta(hours=h), np.nan)
        cat = category(v)
        c.markdown(f"<div class='card' style='background:{COLORS[cat]}'>+{h} h<h1>{v:.0f}</h1>{cat}"
                   f"<br><small>actual: {'n/a' if np.isnan(actual) else f'{actual:.0f}'}</small></div>", unsafe_allow_html=True)
    hist = D.aqi[origin - pd.Timedelta(hours=72): origin + pd.Timedelta(hours=24)]
    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist, name="Observed", line=dict(color="#0284c7", width=2.5))
    fig.add_scatter(x=[origin + pd.Timedelta(hours=h) for h in fut], y=list(fut.values()), name="XGBoost forecast",
                    mode="markers+lines", marker=dict(size=14, color="#f59e0b"), line=dict(dash="dot"))
    fig.add_vline(x=origin, line_dash="dash", line_color="#888")
    st.plotly_chart(fig.update_layout(template=T, height=430, yaxis_title="AQI"), width="stretch")

# ------------------------------------------------------------------ Syllabus labs
elif PAGE == "Syllabus Labs":
    hero("Syllabus Labs")
    tc, tk, tb = st.tabs(["Unit III · Classification", "Unit IV/V · Clustering + PCA", "Unit VI · Bias–Variance"])

    @st.cache_data
    def xy_cls(s, h):
        X, y, tr, feat, med, ok, F = build_xy(frame(s), h)
        return X, pd.cut(y, EDGES, labels=ORDER), tr

    with tc:
        h = st.select_slider("Predict AQI category at horizon (h)", HORIZONS, 6)
        X, yc, tr = xy_cls(S, h)

        @st.cache_data
        def run_cls(s, h):
            X, yc, tr = xy_cls(s, h)
            sc = StandardScaler().fit(X[tr])
            Xt, Xe = sc.transform(X[tr]), sc.transform(X[~tr])
            ytr, yte = yc[tr].astype(str), yc[~tr].astype(str)
            idx = np.random.RandomState(0).choice(len(Xt), min(len(Xt), 6000), replace=False)
            ms = {"k-NN (lazy learning)": KNeighborsClassifier(15), "Naïve Bayes": GaussianNB(),
                  "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=0),
                  "SVM (RBF, 6k sample)": SVC(), "Random Forest": RandomForestClassifier(150, n_jobs=-1, random_state=0)}
            out, cms = [], {}
            for n, m in ms.items():
                fit_idx = idx if n.startswith("SVM") else slice(None)
                m.fit(Xt[fit_idx], ytr.iloc[fit_idx] if n.startswith("SVM") else ytr)
                p = m.predict(Xe)
                out.append(dict(model=n, accuracy=accuracy_score(yte, p), macro_F1=f1_score(yte, p, average="macro"),
                                weighted_F1=f1_score(yte, p, average="weighted")))
                lab = [c for c in ORDER if c in set(yte) | set(p)]
                cms[n] = (pd.DataFrame(confusion_matrix(yte, p, labels=lab), index=lab, columns=lab),
                          pd.DataFrame(classification_report(yte, p, output_dict=True, zero_division=0)).T.round(3))
            return pd.DataFrame(out).round(3), cms

        with st.spinner("Training 5 classifiers…"):
            tab, cms = run_cls(S, h)
        st.dataframe(tab, width="stretch", hide_index=True)
        m = st.selectbox("Inspect model", list(cms))
        a, b = st.columns(2)
        a.plotly_chart(px.imshow(cms[m][0], text_auto=True, template=T, color_continuous_scale="GnBu", title="Confusion matrix",
                                 labels=dict(x="Predicted", y="Actual")), width="stretch")
        b.dataframe(cms[m][1], width="stretch")
    with tk:
        P24 = D.aqi.groupby([D.index.date, D.index.hour]).mean().unstack()
        P24 = P24[P24.notna().sum(axis=1) >= 20].apply(lambda r: r.fillna(r.mean()), axis=1)
        if len(P24) < 100:
            st.warning("Not enough complete days at this station for clustering.")
        else:
            st.caption("Each data point is one **day** (its 24 hourly AQI values). Clusters = typical daily pollution regimes.")
            Zs = StandardScaler(with_std=False).fit_transform(P24.values)
            ks = range(2, 9)
            inert, sil = [], []
            for k in ks:
                km = KMeans(k, n_init=5, random_state=0).fit(Zs)
                inert.append(km.inertia_)
                sil.append(silhouette_score(Zs, km.labels_, sample_size=min(len(Zs), 2000), random_state=0))
            a, b = st.columns(2)
            a.plotly_chart(px.line(x=list(ks), y=inert, markers=True, template=T, title="Elbow method", labels=dict(x="k", y="Inertia")), width="stretch")
            b.plotly_chart(px.line(x=list(ks), y=sil, markers=True, template=T, title="Silhouette score", labels=dict(x="k", y="Silhouette")), width="stretch")
            k = st.slider("Number of clusters (k)", 2, 8, 4)
            labs = KMeans(k, n_init=10, random_state=0).fit_predict(Zs)
            pca = PCA(2).fit(Zs)
            Pc = pca.transform(Zs)
            a, b = st.columns(2)
            a.plotly_chart(px.scatter(x=Pc[:, 0], y=Pc[:, 1], color=labs.astype(str), template=T, opacity=.65,
                                      title=f"Daily regimes in PCA space (2 PCs explain {pca.explained_variance_ratio_.sum() * 100:.0f}% variance)",
                                      labels=dict(x="PC1", y="PC2", color="cluster")), width="stretch")
            full = PCA().fit(Zs).explained_variance_ratio_[:10]
            b.plotly_chart(px.bar(x=[f"PC{i + 1}" for i in range(len(full))], y=full, template=T, title="PCA explained variance"), width="stretch")
            prof = pd.DataFrame(P24.values).groupby(labs).mean()
            prof.columns = range(24)
            long = prof.T.reset_index().melt("index", var_name="cluster", value_name="AQI").assign(cluster=lambda x: x.cluster.astype(str))
            st.plotly_chart(px.line(long, x="index", y="AQI", color="cluster", template=T, title="Average 24-hour AQI curve of each regime",
                                    labels=dict(index="Hour of day")), width="stretch")
            summ = pd.DataFrame({"days": pd.Series(labs).value_counts().sort_index(), "mean AQI": prof.mean(axis=1).round(0),
                                 "peak hour": prof.idxmax(axis=1)})
            st.dataframe(summ, width="stretch")
    with tb:
        X, y, tr, feat, med, ok, F = build_xy(D, 6)
        rows = []
        for dpt in range(1, 21):
            t = DecisionTreeRegressor(max_depth=dpt, random_state=0).fit(X[tr], y[tr])
            rows += [dict(depth=dpt, set="Train", RMSE=np.sqrt(mean_squared_error(y[tr], t.predict(X[tr])))),
                     dict(depth=dpt, set="Test", RMSE=np.sqrt(mean_squared_error(y[~tr], t.predict(X[~tr]))))]
        bv = pd.DataFrame(rows)
        best = bv[bv.set == "Test"].sort_values("RMSE").iloc[0]
        st.plotly_chart(px.line(bv, x="depth", y="RMSE", color="set", markers=True, template=T,
                                title="Bias–variance trade-off: decision-tree depth (+6 h forecast)").add_vline(x=best.depth, line_dash="dash"), width="stretch")
        st.info(f"Shallow trees **underfit** (high bias). Deep trees **overfit** (train error → 0, test error rises = high variance). "
                f"Test error is lowest at depth **{int(best.depth)}**. Random Forest (bagging) and XGBoost (boosting) are the ensemble fixes.")

# ------------------------------------------------------------------ Research summary
else:
    hero("Research Summary")
    st.markdown("### Comparative Evaluation of Machine Learning and Deep Learning Models for Short-Term Air Quality Prediction")
    st.markdown("**Research question:** how does forecast skill degrade from 1 h to 6 h to 24 h, and which model family degrades most gracefully?")
    agg = RES[RES.model != "Persistence"].groupby(["horizon", "model"]).R2.mean().unstack()
    st.plotly_chart(px.imshow(agg.round(3), text_auto=True, template=T, color_continuous_scale="Tealgrn", aspect="auto",
                              title="Mean R² across all stations", labels=dict(x="Model", y="Horizon (h)")), width="stretch")
    best = RES[RES.model != "Persistence"].groupby("horizon").apply(lambda g: g.groupby("model").R2.mean().idxmax())
    st.markdown("**Auto-generated findings (from your results):**\n" + "\n".join(
        f"- At **+{h} h**, the best model on average is **{m}** (mean R² {agg.loc[h, m]:.3f})." for h, m in best.items()))
    st.markdown("""
| Syllabus unit | Where it appears |
|---|---|
| I Data preparation | Data Explorer: resampling, cleaning, imputation, feature engineering |
| II Regression | Linear Regression baseline; MAE / MSE / RMSE / R² everywhere |
| III Classification | Syllabus Labs: k-NN, Naïve Bayes, Decision Tree, SVM + F1, confusion matrix |
| IV Clustering | K-Means on daily 24-hour AQI profiles → pollution regimes |
| V PCA & Neural nets | PCA projection; LSTM (optional) |
| VI Model performance | Bias–variance curve; bagging (RF) vs boosting (XGBoost) |
""")
    st.markdown("**Data:** CPCB (Central Pollution Control Board) hourly AQI for 9 stations, 2017-2023, consolidated from the CPCB AQI repository (github.com/Vonter/india-cpcb-aqi). "
                "Limitations: AQI only (no raw pollutants or weather), 9 stations, chronological hold-out rather than rolling-origin CV.")
    st.download_button("Download results.csv", RES.to_csv(index=False), "results.csv")
