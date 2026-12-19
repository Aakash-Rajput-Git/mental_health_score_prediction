import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Mental Health Score Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #4f46e5;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f9fafb;
        border: 1px solid #e5e7eb;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .score-big {
        font-size: 3.5rem;
        font-weight: 800;
        line-height: 1;
    }
    .score-label {
        font-size: 0.85rem;
        color: #6b7280;
        margin-top: 0.3rem;
    }
    .stSlider > div { padding-top: 0.4rem; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════
CSV_PATH = os.path.join(os.path.dirname(__file__),
                        "Student Social Media And Mental Health Impact.csv")

@st.cache_data
def load_data():
    df = pd.read_csv(CSV_PATH)
    return df


# ═══════════════════════════════════════════════════════════════════════════
#  PURE-NUMPY RANDOM FOREST (no sklearn dependency)
# ═══════════════════════════════════════════════════════════════════════════
class DecisionTreeRegressor:
    """Minimal CART decision-tree regressor (variance reduction)."""

    def __init__(self, max_depth=6, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build(X, y, depth=0)

    def _build(self, X, y, depth):
        n = len(y)
        leaf_val = float(np.mean(y))
        if depth >= self.max_depth or n < self.min_samples_split or np.var(y) < 1e-6:
            return leaf_val
        best_feat, best_thr, best_var = None, None, np.inf
        for feat in range(X.shape[1]):
            thresholds = np.unique(X[:, feat])
            if len(thresholds) > 20:                       # sample candidate splits
                thresholds = np.percentile(X[:, feat], np.linspace(5, 95, 20))
            for thr in thresholds:
                lm = X[:, feat] <= thr
                if lm.sum() < 2 or (~lm).sum() < 2:
                    continue
                var = (np.var(y[lm]) * lm.sum() + np.var(y[~lm]) * (~lm).sum()) / n
                if var < best_var:
                    best_var, best_feat, best_thr = var, feat, thr
        if best_feat is None:
            return leaf_val
        lm = X[:, best_feat] <= best_thr
        return {
            "feat": best_feat, "thr": best_thr,
            "left":  self._build(X[lm],  y[lm],  depth + 1),
            "right": self._build(X[~lm], y[~lm], depth + 1),
        }

    def _predict_one(self, x, node):
        if not isinstance(node, dict):
            return node
        return self._predict_one(x, node["left"] if x[node["feat"]] <= node["thr"] else node["right"])

    def predict(self, X):
        return np.array([self._predict_one(row, self.tree) for row in X])


class RandomForestRegressor:
    """Bagging ensemble of DecisionTreeRegressors."""

    def __init__(self, n_estimators=60, max_depth=6, min_samples_split=10, max_features=0.7):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []
        self.feat_indices = []

    def fit(self, X, y):
        rng = np.random.RandomState(42)
        n, p = X.shape
        n_feat = max(1, int(p * self.max_features))
        self.trees = []
        self.feat_indices = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, n, replace=True)
            fi = rng.choice(p, n_feat, replace=False)
            self.feat_indices.append(fi)
            tree = DecisionTreeRegressor(self.max_depth, self.min_samples_split)
            tree.fit(X[idx][:, fi], y[idx])
            self.trees.append(tree)

    def predict(self, X):
        preds = np.array([t.predict(X[:, fi]) for t, fi in zip(self.trees, self.feat_indices)])
        return preds.mean(axis=0)


# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING & MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════════
GENDER_MAP       = {"Male": 0, "Female": 1}
LEVEL_MAP        = {"High School": 0, "Undergraduate": 1, "Graduate": 2}
STRESS_MAP       = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
PLATFORM_CATS    = ["Facebook", "Instagram", "LinkedIn", "Snapchat",
                    "TikTok", "Twitter", "WhatsApp", "YouTube", "Other"]
PURPOSE_CATS     = ["Education", "Entertainment", "Networking", "News"]
COUNTRY_CATS     = ["Australia", "Canada", "Germany", "India",
                    "Mexico", "UK", "USA", "Other"]

NUMERIC_FEATS    = ["Age", "Avg_Daily_Usage_Hours", "Daily_Unlocks",
                    "Study_Hours", "Physical_Activity_Hours", "Sleep_Hours_Per_Night"]


def encode_df(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for _, r in df.iterrows():
        row = [
            float(r["Age"]),
            float(GENDER_MAP.get(r["Gender"], 0)),
            float(LEVEL_MAP.get(r["Academic_Level"], 1)),
            float(STRESS_MAP.get(r["Stress_Level"], 1)),
            float(r["Avg_Daily_Usage_Hours"]),
            float(r["Daily_Unlocks"]),
            float(r["Study_Hours"]),
            float(r["Physical_Activity_Hours"]),
            float(r["Sleep_Hours_Per_Night"]),
        ]
        # one-hot platform
        plat = r["Most_Used_Platform"] if r["Most_Used_Platform"] in PLATFORM_CATS[:-1] else "Other"
        row += [1.0 if plat == c else 0.0 for c in PLATFORM_CATS]
        # one-hot purpose
        purp = r["Purpose_Of_Use"] if r["Purpose_Of_Use"] in PURPOSE_CATS else "Entertainment"
        row += [1.0 if purp == c else 0.0 for c in PURPOSE_CATS]
        # one-hot country
        ctry = r["Country"] if r["Country"] in COUNTRY_CATS[:-1] else "Other"
        row += [1.0 if ctry == c else 0.0 for c in COUNTRY_CATS]
        rows.append(row)
    return np.array(rows, dtype=np.float64)


@st.cache_resource
def train_model():
    df = load_data()
    X = encode_df(df)
    y = df["Mental_Health_Score"].values.astype(np.float64)

    # train/val split (80/20 deterministic)
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y))
    split = int(0.8 * len(y))
    tr, va = idx[:split], idx[split:]

    # Normalise numeric features (first 9 columns)
    means = X[tr, :9].mean(axis=0)
    stds  = X[tr, :9].std(axis=0) + 1e-8
    X[:, :9] = (X[:, :9] - means) / stds

    model = RandomForestRegressor(n_estimators=60, max_depth=7, min_samples_split=8)
    model.fit(X[tr], y[tr])

    val_preds = model.predict(X[va])
    ss_res = np.sum((y[va] - val_preds) ** 2)
    ss_tot = np.sum((y[va] - y[va].mean()) ** 2)
    r2  = 1 - ss_res / ss_tot
    mae = np.mean(np.abs(y[va] - val_preds))
    rmse = np.sqrt(np.mean((y[va] - val_preds) ** 2))

    return model, means, stds, r2, mae, rmse, df


def encode_input(inputs: dict, means, stds) -> np.ndarray:
    row = [
        float(inputs["Age"]),
        float(GENDER_MAP.get(inputs["Gender"], 0)),
        float(LEVEL_MAP.get(inputs["Academic_Level"], 1)),
        float(STRESS_MAP.get(inputs["Stress_Level"], 1)),
        float(inputs["Avg_Daily_Usage_Hours"]),
        float(inputs["Daily_Unlocks"]),
        float(inputs["Study_Hours"]),
        float(inputs["Physical_Activity_Hours"]),
        float(inputs["Sleep_Hours_Per_Night"]),
    ]
    plat = inputs["Most_Used_Platform"] if inputs["Most_Used_Platform"] in PLATFORM_CATS[:-1] else "Other"
    row += [1.0 if plat == c else 0.0 for c in PLATFORM_CATS]
    purp = inputs["Purpose_Of_Use"] if inputs["Purpose_Of_Use"] in PURPOSE_CATS else "Entertainment"
    row += [1.0 if purp == c else 0.0 for c in PURPOSE_CATS]
    ctry = inputs["Country"] if inputs["Country"] in COUNTRY_CATS[:-1] else "Other"
    row += [1.0 if ctry == c else 0.0 for c in COUNTRY_CATS]
    X = np.array([row], dtype=np.float64)
    X[0, :9] = (X[0, :9] - means) / stds
    return X


def score_color(score):
    if score >= 7.5:
        return "#16a34a", "🟢 Good"
    elif score >= 5.5:
        return "#d97706", "🟡 Moderate"
    else:
        return "#dc2626", "🔴 Needs Attention"


# ═══════════════════════════════════════════════════════════════════════════
#  LOAD & TRAIN
# ═══════════════════════════════════════════════════════════════════════════
with st.spinner("Training model on dataset…"):
    model, feat_means, feat_stds, r2, mae, rmse, df = train_model()


# ═══════════════════════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">🧠 Mental Health Score Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Predict a student\'s Mental Health Score (1–10) based on social media usage and lifestyle factors.</div>', unsafe_allow_html=True)

# Model metrics banner
c1, c2, c3, c4 = st.columns(4)
c1.metric("📊 Training Records", f"{len(df):,}")
c2.metric("R² Score", f"{r2:.3f}")
c3.metric("MAE", f"{mae:.3f}")
c4.metric("RMSE", f"{rmse:.3f}")
st.divider()


# ═══════════════════════════════════════════════════════════════════════════
#  TABS
# ═══════════════════════════════════════════════════════════════════════════
tab_pred, tab_explore, tab_insights = st.tabs(["🔮 Predict", "📈 Data Explorer", "💡 Insights"])


# ───────────────────────────────────────────────────────────────────────────
# TAB 1 – PREDICT
# ───────────────────────────────────────────────────────────────────────────
with tab_pred:
    st.subheader("Enter Student Profile")

    col_l, col_r = st.columns([1, 1], gap="large")

    with col_l:
        st.markdown("#### 👤 Demographics")
        age = st.slider("Age", 15, 30, 21)
        gender = st.selectbox("Gender", ["Male", "Female"])
        country = st.selectbox("Country", ["India", "USA", "Canada", "Australia", "UK", "Germany", "Mexico", "Other"])
        academic_level = st.selectbox("Academic Level", ["High School", "Undergraduate", "Graduate"])

        st.markdown("#### 📱 Social Media")
        platform = st.selectbox("Most Used Platform",
                                ["Instagram", "TikTok", "YouTube", "Facebook",
                                 "LinkedIn", "Twitter", "Snapchat", "WhatsApp", "Other"])
        purpose = st.selectbox("Purpose of Use", ["Entertainment", "Education", "Networking", "News"])
        avg_usage = st.slider("Avg Daily Usage (hrs)", 0.5, 12.0, 5.0, 0.1)
        unlocks = st.slider("Daily Phone Unlocks", 10, 400, 150)

    with col_r:
        st.markdown("#### 📚 Lifestyle")
        study_hrs = st.slider("Study Hours / day", 0.0, 12.0, 3.0, 0.1)
        physical = st.slider("Physical Activity (hrs/day)", 0.0, 6.0, 1.5, 0.1)
        sleep = st.slider("Sleep Hours / night", 3.0, 12.0, 6.5, 0.1)
        stress = st.selectbox("Stress Level", ["Low", "Medium", "High", "Very High"])

        st.markdown("#### 🔮 Prediction")
        predict_btn = st.button("Predict Mental Health Score", type="primary", use_container_width=True)

        if predict_btn:
            inputs = {
                "Age": age, "Gender": gender, "Country": country,
                "Academic_Level": academic_level, "Most_Used_Platform": platform,
                "Purpose_Of_Use": purpose, "Avg_Daily_Usage_Hours": avg_usage,
                "Daily_Unlocks": unlocks, "Study_Hours": study_hrs,
                "Physical_Activity_Hours": physical,
                "Sleep_Hours_Per_Night": sleep, "Stress_Level": stress,
            }
            X_inp = encode_input(inputs, feat_means, feat_stds)
            pred = float(model.predict(X_inp)[0])
            pred = max(1.0, min(10.0, pred))

            color, label = score_color(pred)

            st.markdown(f"""
            <div style="background:#f9fafb;border:2px solid {color};border-radius:12px;
                        padding:1.5rem;text-align:center;margin-top:1rem">
                <div style="font-size:0.9rem;color:#6b7280;margin-bottom:0.3rem">Predicted Mental Health Score</div>
                <div style="font-size:4rem;font-weight:900;color:{color};line-height:1">{pred:.1f}<span style="font-size:1.5rem">/10</span></div>
                <div style="font-size:1.1rem;margin-top:0.5rem">{label}</div>
            </div>
            """, unsafe_allow_html=True)

            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Mental Health Score"},
                gauge={
                    "axis": {"range": [1, 10], "tickwidth": 1},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [1, 5.5],  "color": "#fee2e2"},
                        {"range": [5.5, 7.5],"color": "#fef9c3"},
                        {"range": [7.5, 10], "color": "#dcfce7"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.75, "value": pred
                    },
                },
            ))
            fig_gauge.update_layout(height=280, margin=dict(t=40, b=20, l=20, r=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Personalised tips
            st.markdown("#### 💬 Personalised Tips")
            tips = []
            if sleep < 7:
                tips.append("😴 **Sleep more** — aim for 7–9 hrs to improve mental wellbeing.")
            if avg_usage > 5:
                tips.append("📵 **Reduce screen time** — high usage (>5 hrs) is linked to lower scores.")
            if physical < 1:
                tips.append("🏃 **Increase physical activity** — even 30 min/day helps significantly.")
            if study_hrs < 2:
                tips.append("📖 **Study more consistently** — structured learning reduces anxiety.")
            if stress in ("High", "Very High"):
                tips.append("🧘 **Manage stress** — try mindfulness, journaling, or speaking to a counsellor.")
            if unlocks > 200:
                tips.append("🔔 **Reduce phone unlocks** — frequent checking disrupts focus and rest.")
            if not tips:
                tips.append("✅ Your profile suggests a healthy balance. Keep it up!")
            for t in tips:
                st.markdown(f"- {t}")


# ───────────────────────────────────────────────────────────────────────────
# TAB 2 – DATA EXPLORER
# ───────────────────────────────────────────────────────────────────────────
with tab_explore:
    st.subheader("Dataset Explorer")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        gender_filter = st.multiselect("Filter by Gender", df["Gender"].unique().tolist(),
                                       default=df["Gender"].unique().tolist())
    with col_f2:
        level_filter = st.multiselect("Filter by Academic Level", df["Academic_Level"].unique().tolist(),
                                      default=df["Academic_Level"].unique().tolist())

    fdf = df[df["Gender"].isin(gender_filter) & df["Academic_Level"].isin(level_filter)]
    st.caption(f"Showing {len(fdf):,} of {len(df):,} records")

    r1c1, r1c2 = st.columns(2)

    with r1c1:
        fig1 = px.histogram(fdf, x="Mental_Health_Score", nbins=25,
                            title="Distribution of Mental Health Scores",
                            color_discrete_sequence=["#4f46e5"])
        fig1.update_layout(bargap=0.05, height=320)
        st.plotly_chart(fig1, use_container_width=True)

    with r1c2:
        fig2 = px.box(fdf, x="Stress_Level", y="Mental_Health_Score",
                      category_orders={"Stress_Level": ["Low", "Medium", "High", "Very High"]},
                      title="Mental Health Score by Stress Level",
                      color="Stress_Level",
                      color_discrete_map={"Low":"#16a34a","Medium":"#d97706",
                                          "High":"#ea580c","Very High":"#dc2626"})
        fig2.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig2, use_container_width=True)

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        fig3 = px.scatter(fdf.sample(min(1000, len(fdf)), random_state=1),
                          x="Avg_Daily_Usage_Hours", y="Mental_Health_Score",
                          color="Stress_Level", opacity=0.5,
                          title="Usage Hours vs Mental Health Score",
                          category_orders={"Stress_Level": ["Low","Medium","High","Very High"]},
                          color_discrete_map={"Low":"#16a34a","Medium":"#d97706",
                                              "High":"#ea580c","Very High":"#dc2626"})
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)

    with r2c2:
        plat_avg = fdf.groupby("Most_Used_Platform")["Mental_Health_Score"].mean().reset_index()
        plat_avg.columns = ["Platform", "Avg_MHS"]
        plat_avg = plat_avg.sort_values("Avg_MHS", ascending=True)
        fig4 = px.bar(plat_avg, x="Avg_MHS", y="Platform", orientation="h",
                      title="Avg Mental Health Score by Platform",
                      color="Avg_MHS", color_continuous_scale="RdYlGn",
                      range_color=[5, 8])
        fig4.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Raw Data Sample")
    st.dataframe(fdf.head(100), use_container_width=True, height=300)


# ───────────────────────────────────────────────────────────────────────────
# TAB 3 – INSIGHTS
# ───────────────────────────────────────────────────────────────────────────
with tab_insights:
    st.subheader("Dataset Insights")

    r1c1, r1c2, r1c3 = st.columns(3)

    with r1c1:
        fig5 = px.pie(df, names="Most_Used_Platform", title="Platform Share",
                      hole=0.4, color_discrete_sequence=px.colors.qualitative.Set3)
        fig5.update_layout(height=320)
        st.plotly_chart(fig5, use_container_width=True)

    with r1c2:
        fig6 = px.pie(df, names="Purpose_Of_Use", title="Purpose of Use",
                      hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
        fig6.update_layout(height=320)
        st.plotly_chart(fig6, use_container_width=True)

    with r1c3:
        stress_counts = df["Stress_Level"].value_counts().reindex(["Low","Medium","High","Very High"])
        fig7 = px.bar(x=stress_counts.index, y=stress_counts.values,
                      title="Stress Level Distribution",
                      labels={"x": "Stress Level", "y": "Count"},
                      color=stress_counts.index,
                      color_discrete_map={"Low":"#16a34a","Medium":"#d97706",
                                          "High":"#ea580c","Very High":"#dc2626"})
        fig7.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig7, use_container_width=True)

    # Correlation heatmap using numeric columns
    num_cols = ["Age", "Avg_Daily_Usage_Hours", "Daily_Unlocks",
                "Study_Hours", "Physical_Activity_Hours",
                "Sleep_Hours_Per_Night", "Mental_Health_Score"]
    corr = df[num_cols].corr()
    fig8 = px.imshow(corr, text_auto=".2f", aspect="auto",
                     title="Correlation Heatmap",
                     color_continuous_scale="RdBu_r", range_color=[-1, 1])
    fig8.update_layout(height=400)
    st.plotly_chart(fig8, use_container_width=True)

    # Average MHS by academic level and gender
    pivot = df.groupby(["Academic_Level", "Gender"])["Mental_Health_Score"].mean().reset_index()
    fig9 = px.bar(pivot, x="Academic_Level", y="Mental_Health_Score", color="Gender",
                  barmode="group", title="Avg Mental Health Score by Academic Level & Gender",
                  category_orders={"Academic_Level": ["High School", "Undergraduate", "Graduate"]},
                  color_discrete_map={"Male": "#4f46e5", "Female": "#ec4899"})
    fig9.update_layout(height=360)
    st.plotly_chart(fig9, use_container_width=True)

    st.markdown("""
    #### 📌 Key Findings
    - **Very High stress** students have an average MHS ~2 points lower than Low stress peers.
    - **More sleep** and **more study hours** show strong positive correlation with mental health.
    - **Higher daily usage** and **more phone unlocks** correlate negatively with mental health.
    - **LinkedIn & YouTube** users tend to have slightly higher scores than TikTok / Snapchat users.
    - **Physical activity**, even modest amounts, is associated with better mental health outcomes.
    """)

# ─── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("🧠 Mental Health Score Predictor · Built with Streamlit · Model: Random Forest (pure NumPy)")
