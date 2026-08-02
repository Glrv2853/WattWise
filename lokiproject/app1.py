#python -m venv .venv
#.\.venv\Scripts\activate

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="WattWise - Electricity Usage Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Style — dark "grid" theme, reusing WattWise's own chart colors
# (teal = actual, amber = predicted) so the app and the notebook match.
# ----------------------------------------------------------------------------
TEAL = "#2EC4B6"
AMBER = "#FFC145"
INK = "#0B1220"
PANEL = "#121C2E"
LINE = "#223252"
TEXT = "#E7EDF7"
SUBTEXT = "#8DA0C2"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@500;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', sans-serif;
}}

.stApp {{
    background:
        radial-gradient(1200px 500px at 15% -10%, rgba(46,196,182,0.10), transparent 60%),
        radial-gradient(900px 500px at 100% 0%, rgba(255,193,69,0.08), transparent 55%),
        {INK};
    color: {TEXT};
}}

section[data-testid="stSidebar"] {{
    background: {PANEL};
    border-right: 1px solid {LINE};
}}

/* Header */
.ww-header {{
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 6px 0 2px 0;
}}
.ww-bolt {{
    width: 42px; height: 42px;
    border-radius: 10px;
    background: linear-gradient(135deg, {TEAL}, {AMBER});
    display: flex; align-items: center; justify-content: center;
    font-size: 22px;
    box-shadow: 0 6px 20px rgba(46,196,182,0.25);
}}
.ww-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 30px;
    letter-spacing: -0.01em;
    line-height: 1.1;
    margin: 0;
}}
.ww-sub {{
    color: {SUBTEXT};
    font-size: 14px;
    margin-top: 2px;
}}
.ww-rule {{
    height: 1px;
    background: linear-gradient(90deg, {TEAL}, {LINE} 40%, {LINE} 60%, {AMBER});
    opacity: 0.55;
    margin: 18px 0 22px 0;
}}

/* Section labels */
.ww-section {{
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 15px;
    color: {TEXT};
    display: flex; align-items: center; gap: 8px;
    margin-bottom: 2px;
}}
.ww-section-sub {{
    color: {SUBTEXT};
    font-size: 12.5px;
    margin-bottom: 10px;
}}

/* Card containers around each input group */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {PANEL};
    border: 1px solid {LINE} !important;
    border-radius: 14px;
}}

/* Inputs */
div[data-baseweb="select"] > div, .stNumberInput input {{
    background-color: #0E1830 !important;
    border-color: {LINE} !important;
    color: {TEXT} !important;
}}
label {{
    color: {SUBTEXT} !important;
    font-size: 12.5px !important;
}}

/* Predict button */
.stButton > button {{
    background: linear-gradient(135deg, {TEAL}, #1BA79A);
    color: #06231F;
    font-weight: 700;
    font-family: 'Space Grotesk', sans-serif;
    border: none;
    border-radius: 10px;
    padding: 0.65em 1.2em;
    width: 100%;
    box-shadow: 0 6px 18px rgba(46,196,182,0.25);
    transition: transform 0.05s ease-in-out;
}}
.stButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(46,196,182,0.35);
}}

/* Result card */
.ww-result {{
    background: linear-gradient(135deg, rgba(46,196,182,0.14), rgba(255,193,69,0.10));
    border: 1px solid {LINE};
    border-radius: 16px;
    padding: 22px 26px;
    margin-top: 6px;
}}
.ww-result-label {{
    color: {SUBTEXT};
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}
.ww-result-value {{
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 46px;
    color: {AMBER};
    line-height: 1.15;
}}
.ww-result-note {{
    color: {SUBTEXT};
    font-size: 13px;
    margin-top: 6px;
}}

/* Expander (raw feature list) */
.streamlit-expanderHeader {{
    color: {SUBTEXT} !important;
}}

.ww-footer {{
    color: {SUBTEXT};
    font-size: 12px;
    text-align: center;
    margin-top: 30px;
    opacity: 0.7;
}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("wattwise_rf_model.pkl")


model = load_model()

if hasattr(model, "feature_names_in_"):
    feature_names = list(model.feature_names_in_)
else:
    feature_names = []

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(f"""
<div class="ww-header">
    <div class="ww-bolt">⚡</div>
    <div>
        <div class="ww-title">WattWise</div>
        <div class="ww-sub">Electricity usage predictor — powered by your trained Random Forest model</div>
    </div>
</div>
<div class="ww-rule"></div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### About this model")
    st.markdown(
        "This app loads `wattwise_rf_model.pkl` and lets you enter feature "
        "values to get a predicted daily electricity consumption (kWh)."
    )
    st.markdown("### Model features")
    st.caption(f"{len(feature_names)} features detected from the saved model.")
    with st.expander("Show raw feature list"):
        st.write(feature_names)
    st.markdown("---")
    st.caption("Same inputs and prediction logic as before — this pass only updates the UI.")

# ----------------------------------------------------------------------------
# Group features for a friendlier layout — purely visual grouping,
# the underlying feature set and widget types are unchanged.
# ----------------------------------------------------------------------------
WEATHER_KEYS = ["awnd", "prcp", "tmax", "tmin", "temp_range", "temp"]
CALENDAR_KEYS = ["month", "day_of_week", "weekday", "is_weekend", "weekend"]
HISTORY_KEYS = ["lag", "rolling", "roll"]

weather_feats, calendar_feats, history_feats, other_feats = [], [], [], []
for feature in feature_names:
    f = feature.lower()
    if any(k in f for k in WEATHER_KEYS):
        weather_feats.append(feature)
    elif any(k in f for k in CALENDAR_KEYS):
        calendar_feats.append(feature)
    elif any(k in f for k in HISTORY_KEYS):
        history_feats.append(feature)
    else:
        other_feats.append(feature)

user_input = {}


def render_feature_input(feature, container):
    f = feature.lower()
    if f == "month":
        user_input[feature] = container.selectbox(feature, list(range(1, 13)))
    elif f in ["day_of_week", "weekday"]:
        user_input[feature] = container.selectbox(feature, list(range(0, 7)))
    elif f in ["is_weekend", "weekend"]:
        user_input[feature] = container.selectbox(feature, [0, 1])
    else:
        user_input[feature] = container.number_input(feature, value=0.0, format="%.2f")


groups = [
    ("🌤️ Weather", "Temperature, precipitation, wind", weather_feats),
    ("📅 Calendar", "Day, weekend flag, month", calendar_feats),
    ("📈 Recent usage", "Lag and rolling-window features", history_feats),
    ("🧩 Other inputs", "Any remaining model features", other_feats),
]
active_groups = [g for g in groups if g[2]]

if active_groups:
    cols = st.columns(len(active_groups))
    for col, (title, subtitle, feats) in zip(cols, active_groups):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="ww-section">{title}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="ww-section-sub">{subtitle}</div>', unsafe_allow_html=True)
                for feature in feats:
                    render_feature_input(feature, st)
else:
    st.warning("No features found on the loaded model.")

st.write("")
predict_col, _ = st.columns([1, 3])
run_predict = predict_col.button("⚡ Predict consumption")

st.write("")

if run_predict:
    input_df = pd.DataFrame([user_input])

    with st.expander("Input sent to model", expanded=False):
        st.dataframe(input_df, use_container_width=True)

    prediction = model.predict(input_df)[0]

    st.markdown(f"""
    <div class="ww-result">
        <div class="ww-result-label">Predicted daily consumption</div>
        <div class="ww-result-value">{prediction:,.2f} <span style="font-size:22px;color:{SUBTEXT};">kWh</span></div>
        <div class="ww-result-note">Based on the {len(feature_names)} feature values entered above.</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="ww-footer">WattWise · Random Forest model served locally via Streamlit</div>', unsafe_allow_html=True)

#.\venv\Scripts\python.exe -m pip install -r requirements.txt
#.\venv\Scripts\python.exe -m streamlit run app.py


# Some commonly used elements in Streamlit are:
# st.title() to display the main title
# st.header() and st.subheader() to create section headings
# st.write() to display text, values, tables, or results
# st.text_input() to take text from the user
# st.number_input() to take numerical input
# st.selectbox() to choose one option from a list
# st.multiselect() to choose multiple options
# st.button() to perform an action when clicked
# st.dataframe() to display data in table form
# st.success(), st.warning(), and st.error() to show messages
# st.sidebar.* to place inputs and options in the sidebar
# st.expander() to hide or show content when needed
