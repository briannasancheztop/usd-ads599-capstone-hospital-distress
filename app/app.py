import sys
from pathlib import Path
import altair as alt
import joblib
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DATA = APP_DIR / "data"
sys.path.insert(0, str(APP_DIR.parent / "src"))  # the saved model needs model_prep to load
from model_prep import FEATURES, FLAGS  # noqa: E402

st.set_page_config(page_title="Hospital Deep Dive", layout="wide")
CCN = "provider_ccn"

TYPE_LABELS = {"STH": "Short-term acute", "CAH": "Critical access"}
LOCATION_LABELS = {"R": "Rural", "U": "Urban"}


@st.cache_data
def load_data():
    def read(name):
        return pd.read_csv(DATA / name, dtype={CCN: str})

    scores = read("risk_scores_latest.csv")
    inputs = read("model_inputs_latest.csv")
    inputs[FLAGS] = inputs[FLAGS].astype(float)
    history = read("history.csv")
    shap_vals = read("shap_values_latest.csv")
    bounds = pd.read_csv(DATA / "winsor_bounds.csv", index_col=0)

    scores["label"] = (
        scores["hospital_name"].str.title() + " (" + scores["city"].fillna("").str.title()
        + ", " + scores["state_code"] + ")"
    )
    return scores, inputs, history, shap_vals, bounds


@st.cache_resource
def load_model():
    return joblib.load(DATA / "xgb_deploy.joblib")


def risk_tier(pct):
    if pct > 0.90:
        return "Top 10%"
    if pct > 0.80:
        return "Top 20%"
    if pct > 0.70:
        return "Top 30%"
    return "Not flagged"


scores, inputs, history, shap_vals, bounds = load_data()
model = load_model()

# ---------- Hospital search ----------
st.title("Hospital Deep Dive")
st.caption("Predicted risk of financial distress in 2023, based on FY2022 CMS cost reports.")

options = scores.sort_values("label")[CCN].tolist()
labels = dict(zip(scores[CCN], scores["label"]))

# If Tableau opens this page with ?ccn=XXXXXX, start on that hospital
start_ccn = st.query_params.get("ccn")
start_index = options.index(start_ccn) if start_ccn in options else None

ccn = st.selectbox(
    "Search for a hospital",
    options,
    index=start_index,
    format_func=lambda c: labels[c],
    placeholder="Type a hospital name...",
)
if ccn is None:
    st.info("Start typing a hospital name to see its risk profile.")
    st.stop()
st.query_params["ccn"] = ccn

h = scores.loc[scores[CCN] == ccn].iloc[0]

# ---------- Header ----------
st.header(labels[ccn])
st.write(
    f"CCN {ccn} · {TYPE_LABELS.get(h['ccn_facility_type'], h['ccn_facility_type'])} · "
    f"{h['control_group']} · {LOCATION_LABELS.get(h['rural_urban'], 'Unknown location')}"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Risk percentile", f"{h['risk_percentile']:.0%}")
c2.metric("Risk tier", risk_tier(h["risk_percentile"]))
c3.metric("Total margin (FY2022)", f"{h['total_margin']:.1%}")
c4.metric("Days cash on hand (cash only)", f"{h['days_cash_on_hand']:.0f}")
st.caption(
    "Risk percentile ranks this hospital against all 4,536 scored hospitals. "
    "It is a ranking, not a probability."
)

_info = inputs.loc[inputs[CCN] == ccn].iloc[0]
if _info["partial_year"] == 1:
    st.warning(
        f"This hospital's FY2022 report covers only {int(_info['period_days'])} days, not a full year. "
        "Revenue and size figures may look smaller than a normal year."
    )
    
summary_box = st.container()  # the AI summary is filled in at the bottom of the script

# ---------- Plain-language names for model features ----------
FEATURE_LABELS = {
    "operating_margin": "Operating margin",
    "total_margin": "Total margin",
    "current_ratio": "Current ratio",
    "days_cash_on_hand": "Days cash on hand",
    "days_in_ar": "Days in accounts receivable",
    "debt_ratio": "Debt ratio",
    "occupancy": "Occupancy rate",
    "medicare_share": "Medicare share of patient days",
    "medicaid_share": "Medicaid share of patient days",
    "log_beds": "Hospital size (beds)",
    "log_revenue": "Hospital size (revenue)",
    "revenue_growth": "Revenue growth",
    "balance_sheet_missing": "Balance sheet missing",
    "medicaid_days_missing": "Medicaid days missing",
    "negative_liabilities": "Negative liabilities reported",
    "neg_margin_last_year": "Negative margin last year",
}
for col in ["total_margin", "operating_margin", "days_cash_on_hand", "current_ratio", "debt_ratio"]:
    FEATURE_LABELS[f"{col}_lag1"] = FEATURE_LABELS[col] + " (last year)"
    FEATURE_LABELS[f"{col}_chg"] = "Change in " + FEATURE_LABELS[col].lower()

PERCENT_FEATURES = {"operating_margin", "total_margin", "occupancy", "medicare_share",
                    "medicaid_share", "revenue_growth"}


def feature_label(name):
    if name.startswith("missingindicator_"):
        return "Missing: " + feature_label(name.replace("missingindicator_", ""))
    if name.startswith("ccn_facility_type_"):
        return "Facility type: " + TYPE_LABELS.get(name.split("_")[-1], name.split("_")[-1])
    if name.startswith("control_group_"):
        return "Ownership: " + name.replace("control_group_", "")
    if name.startswith("rural_urban_"):
        return "Location: " + LOCATION_LABELS.get(name.split("_")[-1], "Unknown")
    return FEATURE_LABELS.get(name, name)


def feature_value(name, row):
    """The hospital's actual value for a feature, formatted for people."""
    if name not in row.index:
        return ""
    v = row[name]
    if pd.isna(v):
        return "missing"
    base = name.replace("_lag1", "").replace("_chg", "")
    if name in FLAGS:
        return "yes" if v == 1 else "no"
    if name == "log_revenue":
        return f"${(2.718281828 ** v - 1) / 1e6:,.1f}M revenue"
    if name == "log_beds":
        return f"{2.718281828 ** v - 1:,.0f} beds"
    if base in PERCENT_FEATURES:
        return f"{v * 100:+.1f} pts" if name.endswith("_chg") else f"{v:.1%}"
    if base in ("days_cash_on_hand", "days_in_ar"):
        return f"{v:+,.0f} days" if name.endswith("_chg") else f"{v:,.0f} days"
    return f"{v:+,.2f}" if name.endswith("_chg") else f"{v:,.2f}"


row_in = inputs.loc[inputs[CCN] == ccn].iloc[0]

# ---------- Why this hospital is flagged ----------
st.subheader("What drives this hospital's risk")
sv = shap_vals.loc[shap_vals[CCN] == ccn].drop(columns=CCN).iloc[0].astype(float)
up = sv[sv > 0].nlargest(5)
down = sv[sv < 0].nsmallest(3)

drivers = pd.DataFrame({
    "feature": [feature_label(f) for f in list(up.index) + list(down.index)],
    "value": [feature_value(f, row_in) for f in list(up.index) + list(down.index)],
    "impact": list(up.values) + list(down.values),
})
drivers["direction"] = drivers["impact"].map(lambda x: "Raises risk" if x > 0 else "Lowers risk")

chart = alt.Chart(drivers).mark_bar().encode(
    x=alt.X("impact:Q", title="Impact on risk score (SHAP value)"),
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=300)),
    color=alt.Color("direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                   range=["#d9534f", "#5b9bd5"]),
                    legend=alt.Legend(title=None, orient="bottom")),
    tooltip=["feature", "value", alt.Tooltip("impact:Q", format="+.2f")],
).properties(height=40 * len(drivers) + 40)

left, right = st.columns([3, 2])
left.altair_chart(chart, width="stretch")
with right:
    st.markdown("**Raising risk**")
    for f, v in up.items():
        st.markdown(f"- {feature_label(f)}: {feature_value(f, row_in)}")
    st.markdown("**Lowering risk**")
    for f, v in down.items():
        st.markdown(f"- {feature_label(f)}: {feature_value(f, row_in)}")
st.caption("Bars show how much each factor moved this hospital's score compared with an average hospital.")

# ---------- Financial trends ----------
st.subheader("Financial trends, 2015 to 2022")
hist = history.loc[history[CCN] == ccn].sort_values("file_year").set_index("file_year")
hist.index = hist.index.astype(str)

t1, t2 = st.columns(2)
t1.markdown("**Margins (%)**")
t1.line_chart((hist[["total_margin", "operating_margin"]] * 100)
              .rename(columns={"total_margin": "Total margin", "operating_margin": "Operating margin"}))
t2.markdown("**Days cash on hand**")
t2.line_chart(hist[["days_cash_on_hand"]].rename(columns={"days_cash_on_hand": "Days cash"}))
t3, t4 = st.columns(2)
t3.markdown("**Debt ratio**")
t3.line_chart(hist[["debt_ratio"]].rename(columns={"debt_ratio": "Debt ratio"}))
t4.markdown("**Occupancy (%)**")
t4.line_chart((hist[["occupancy"]] * 100).rename(columns={"occupancy": "Occupancy"}))
st.caption(
    f"Values are capped at the 1st and 99th percentile of all hospitals. For example, a total "
    f"margin of {bounds.loc['total_margin', 'lower']:.1%} means that margin or worse. "
    "Missing years mean the hospital did not file a usable report."
)

# ---------- Peer comparison ----------
st.subheader("How it compares with similar hospitals")
peers_all = inputs.copy()
peers_all["rural_urban"] = peers_all["rural_urban"].fillna("Unknown")
size_pct = peers_all.groupby("ccn_facility_type")["log_revenue"].rank(pct=True)
peers_all["size_band"] = pd.cut(size_pct, [0, 0.25, 0.5, 0.75, 1.0],
                                labels=["smallest 25%", "lower-middle 25%",
                                        "upper-middle 25%", "largest 25%"])
peers_all = peers_all.merge(scores[[CCN, "risk_percentile"]], on=CCN)

me = peers_all.loc[peers_all[CCN] == ccn].iloc[0]
peers = peers_all[
    (peers_all["ccn_facility_type"] == me["ccn_facility_type"])
    & (peers_all["rural_urban"] == me["rural_urban"])
    & (peers_all["size_band"] == me["size_band"])
    & (peers_all[CCN] != ccn)
]

compare_cols = ["risk_percentile", "total_margin", "operating_margin", "days_cash_on_hand",
                "current_ratio", "debt_ratio", "occupancy"]
compare_names = ["Risk percentile", "Total margin", "Operating margin", "Days cash on hand (cash only)",
                 "Current ratio", "Debt ratio", "Occupancy rate"]


def fmt(col, v):
    if pd.isna(v):
        return "missing"
    if col in ("risk_percentile", "total_margin", "operating_margin", "occupancy"):
        return f"{v:.1%}"
    if col == "days_cash_on_hand":
        return f"{v:,.0f}"
    return f"{v:,.2f}"


peer_table = pd.DataFrame({
    "Measure": compare_names,
    "This hospital": [fmt(c, me[c]) for c in compare_cols],
    "Peer median": [fmt(c, peers[c].median()) for c in compare_cols],
})
st.write(
    f"Peers: {len(peers):,} {TYPE_LABELS.get(me['ccn_facility_type'], '').lower()} hospitals, "
    f"{LOCATION_LABELS.get(me['rural_urban'], 'unknown location').lower()}, "
    f"in the {me['size_band']} by revenue."
)
st.dataframe(peer_table, hide_index=True,width="stretch")

# ---------- What-if simulator ----------
st.subheader("What if this hospital's finances changed?")
st.write(
    "Move the sliders to see how the predicted risk would change. "
    "Each slider starts at the hospital's FY2022 value."
)

LEVERS = {  # feature: (label, display scale, slider step)
    "total_margin": ("Total margin (%)", 100, 0.5),
    "operating_margin": ("Operating margin (%)", 100, 0.5),
    "days_cash_on_hand": ("Days cash on hand", 1, 1.0),
    "current_ratio": ("Current ratio", 1, 0.05),
    "debt_ratio": ("Debt ratio", 1, 0.05),
    "occupancy": ("Occupancy rate (%)", 100, 0.5),
}

base_df = inputs.loc[inputs[CCN] == ccn, FEATURES].copy()


def score(df):
    return float(model.predict_proba(df[FEATURES])[:, 1][0])


def percentile_of(s):
    """Where a score would rank among all scored hospitals."""
    return float((scores["risk_score"] <= s).mean())


def apply_changes(df, changes):
    """Set new values and keep the matching year-over-year change features in sync."""
    df = df.copy()
    for col, new in changes.items():
        df[col] = new
        lag = f"{col}_lag1"
        if f"{col}_chg" in df.columns and pd.notna(df[lag].iloc[0]):
            df[f"{col}_chg"] = new - df[lag].iloc[0]
    return df

starts = {}  # slider key -> FY2022 value
for col, (label, scale, step) in LEVERS.items():
    cur = base_df[col].iloc[0]
    if pd.notna(cur):
        lo = float(round(bounds.loc[col, "lower"] * scale, 2))
        hi = float(round(bounds.loc[col, "upper"] * scale, 2))
        key = f"whatif_{col}_{ccn}"
        starts[key] = min(max(float(round(cur * scale, 2)), lo), hi)
        st.session_state.setdefault(key, starts[key])


def reset_sliders():
    for key, value in starts.items():
        st.session_state[key] = value


st.button("Reset sliders", on_click=reset_sliders)

changes = {}
slider_cols = st.columns(3)
for i, (col, (label, scale, step)) in enumerate(LEVERS.items()):
    lo = float(round(bounds.loc[col, "lower"] * scale, 2))
    hi = float(round(bounds.loc[col, "upper"] * scale, 2))
    key = f"whatif_{col}_{ccn}"
    with slider_cols[i % 3]:
        if key not in starts:
            st.slider(label, lo, hi, lo, disabled=True, key=key)
            st.caption("Not reported for this hospital")
            continue
        val = st.slider(label, lo, hi, step=step, key=key)
        if abs(val - starts[key]) > 1e-9:
            changes[col] = val / scale

base_score = score(base_df)
new_score = score(apply_changes(base_df, changes))
base_pct, new_pct = percentile_of(base_score), percentile_of(new_score)

r1, r2, r3 = st.columns(3)
r1.metric("Risk percentile", f"{new_pct:.0%}",
          delta=f"{(new_pct - base_pct) * 100:+.0f} pts" if changes else None,
          delta_color="inverse")
r2.metric("Risk tier", risk_tier(new_pct))
if risk_tier(new_pct) != risk_tier(base_pct):
        r2.caption(f"Was {risk_tier(base_pct)}")
r3.metric("Model risk score", f"{new_score:.3f}",
          delta=f"{new_score - base_score:+.3f}" if changes else None,
          delta_color="inverse")

# Which single change lowers risk the most?
st.markdown("**Which single change helps most?**")
STEPS = {  # feature: (change to test, description)
    "total_margin": (0.05, "Total margin up 5 points"),
    "operating_margin": (0.05, "Operating margin up 5 points"),
    "days_cash_on_hand": (30, "30 more days cash on hand"),
    "current_ratio": (0.5, "Current ratio up 0.5"),
    "debt_ratio": (-0.25, "Debt ratio down 0.25"),
    "occupancy": (0.05, "Occupancy up 5 points"),
}
lever_rows = []
for col, (delta, text) in STEPS.items():
    cur = base_df[col].iloc[0]
    if pd.isna(cur):
        continue
    new = min(max(cur + delta, bounds.loc[col, "lower"]), bounds.loc[col, "upper"])
    if new == cur:
        continue
    p = percentile_of(score(apply_changes(base_df, {col: new})))
    lever_rows.append({"Change": text, "New risk percentile": p, "Effect": p - base_pct})

if lever_rows:
    levers = pd.DataFrame(lever_rows).sort_values("Effect")
    levers["New risk percentile"] = levers["New risk percentile"].map("{:.0%}".format)
    levers["Effect"] = levers["Effect"].map(lambda x: "No clear effect" if abs(x) < 0.02 else f"{x * 100:+.0f} pts")
    st.dataframe(levers, hide_index=True, width="stretch")

st.caption(
    "Each change is tested on its own with everything else held at FY2022 values. "
    "Sliders stop at the capped range the model was trained on. The model shows patterns "
    "in past data, so treat this as a guide for where to look, not a guarantee."
)

# ---------- AI summary (shown near the top, in summary_box) ----------
def build_facts():
    """Every number the AI is allowed to use, taken from this page."""
    tested = [f"{r['Change']}: {r['Effect'] * 100:+.0f} percentile points"
              for r in lever_rows if abs(r["Effect"]) >= 0.02]
    lines = [
        f"Hospital: {labels[ccn]}",
        f"Type: {TYPE_LABELS.get(h['ccn_facility_type'], h['ccn_facility_type'])}, "
        f"{h['control_group']}, {LOCATION_LABELS.get(h['rural_urban'], 'unknown location')}",
        f"Risk percentile: {base_pct:.0%} of 4,536 hospitals (tier: {risk_tier(base_pct)})",
        "Factors raising risk most: "
        + "; ".join(f"{feature_label(f)} = {feature_value(f, row_in)}" for f in up.index),
        "Factors lowering risk most: "
        + ("; ".join(f"{feature_label(f)} = {feature_value(f, row_in)}" for f in down.index) or "none"),
        "This hospital vs peer median: "
        + "; ".join(f"{r['Measure']} {r['This hospital']} vs {r['Peer median']}"
                    for _, r in peer_table.iterrows()),
        "Total margin by year: "
        + ", ".join(f"{y}: {v:.1%}" for y, v in hist["total_margin"].dropna().items()),
        "Days cash on hand by year: "
        + ", ".join(f"{y}: {v:,.0f}" for y, v in hist["days_cash_on_hand"].dropna().items()),
        "Single changes tested by the model: " + ("; ".join(tested) or "none showed a clear effect"),
        f"Note: total margin is capped at {bounds.loc['total_margin', 'lower']:.1%}, so that value "
        "means 'at or below'. Days cash on hand counts cash only, not investments.",
    ]
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You write short briefings for hospital finance leaders. Use only the facts provided. "
    "Do not invent numbers, causes, events, or advice beyond the facts. Write 4 to 6 sentences "
    "of plain language with no jargon and no bullet points. Cover how risky the hospital looks and "
    "the main reasons, how it compares with similar hospitals, the recent trend, and which tested "
    "change would lower risk most. End by noting this is a screening estimate, not a verdict."
)


@st.cache_data(show_spinner=False)
def ai_summary(facts):
    from openai import OpenAI

    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": facts}],
    )
    return response.choices[0].message.content


with summary_box:
    st.subheader("Summary")
    try:
        has_key = "OPENAI_API_KEY" in st.secrets
    except Exception:
        has_key = False

    if not has_key:
        st.info("AI summary is turned off because no OpenAI API key was found.")
    elif st.button("Write an AI summary of this hospital", key=f"ai_{ccn}"):
        with st.spinner("Writing summary..."):
            try:
                st.session_state[f"summary_{ccn}"] = ai_summary(build_facts())
            except Exception as e:
                st.error(f"Could not reach OpenAI: {e}")

    if f"summary_{ccn}" in st.session_state:
        st.markdown(st.session_state[f"summary_{ccn}"])
        with st.expander("Numbers the AI was given"):
            st.text(build_facts())
        st.caption("Written by GPT-4o-mini using only the numbers on this page. Check it against the charts below.")
        
# ---------- One-page PDF report ----------
import io

def pdf_text(s):
    """The built-in PDF fonts only handle basic characters, so swap out the rest."""
    swaps = {"\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
             "\u201c": '"', "\u201d": '"', "\u2022": "-"}
    for a, b in swaps.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def trend_png():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax1 = plt.subplots(figsize=(7.5, 1.9), dpi=150)
    ax1.plot(hist.index, hist["total_margin"] * 100, marker="o", color="#d9534f", label="Total margin (%)")
    ax1.axhline(0, color="grey", lw=0.8)
    ax1.set_ylabel("Total margin (%)", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(hist.index, hist["days_cash_on_hand"], marker="s", color="#5b9bd5", label="Days cash on hand")
    ax2.set_ylabel("Days cash", fontsize=8)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


def build_pdf(summary_text):
    from fpdf import FPDF

    pdf = FPDF(format="letter")
    pdf.set_margins(15, 12, 15)
    pdf.set_auto_page_break(True, 10)
    pdf.add_page()
    W = pdf.epw  # usable page width

    def heading(text):
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 6, pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9)

    def line(text):
        pdf.cell(0, 4.6, pdf_text(text), new_x="LMARGIN", new_y="NEXT")

    def table_row(cells, widths, bold=False):
        pdf.set_font("Helvetica", "B" if bold else "", 9)
        for c, w in zip(cells, widths):
            pdf.cell(w, 5, pdf_text(str(c)), border="B")
        pdf.ln()

    # Title
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 8, pdf_text(labels[ccn]), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90)
    line(f"CCN {ccn} | {TYPE_LABELS.get(h['ccn_facility_type'], h['ccn_facility_type'])} | "
         f"{h['control_group']} | {LOCATION_LABELS.get(h['rural_urban'], 'Unknown location')} | "
         "Financial distress risk report, FY2022 cost report data")
    pdf.set_text_color(0)

    # Key numbers
    heading("Risk at a glance")
    quarter = [W / 4] * 4
    table_row(["Risk percentile", "Risk tier", "Total margin", "Days cash on hand"], quarter, bold=True)
    table_row([f"{base_pct:.0%}", risk_tier(base_pct), f"{h['total_margin']:.1%}",
               f"{h['days_cash_on_hand']:.0f}"], quarter)

    if summary_text:
        heading("Summary")
        pdf.multi_cell(0, 4.6, pdf_text(summary_text))

    heading("What drives the risk")
    for f in up.index[:3]:
        line(f"Raises risk:  {feature_label(f)}: {feature_value(f, row_in)}")
    for f in down.index[:2]:
        line(f"Lowers risk:  {feature_label(f)}: {feature_value(f, row_in)}")

    heading("Compared with similar hospitals")
    line(f"Peers: {len(peers):,} {TYPE_LABELS.get(me['ccn_facility_type'], '').lower()} hospitals, "
         f"{LOCATION_LABELS.get(me['rural_urban'], 'unknown location').lower()}, "
         f"in the {me['size_band']} by revenue.")
    widths = [W * 0.4, W * 0.3, W * 0.3]
    table_row(["Measure", "This hospital", "Peer median"], widths, bold=True)
    for _, r in peer_table.iterrows():
        table_row([r["Measure"], r["This hospital"], r["Peer median"]], widths)

    heading("Financial trend, 2015 to 2022")
    pdf.image(trend_png(), w=W)

    clear = sorted([r for r in lever_rows if abs(r["Effect"]) >= 0.02], key=lambda r: r["Effect"])[:3]
    heading("Which single change helps most")
    if clear:
        widths = [W * 0.5, W * 0.25, W * 0.25]
        table_row(["Change", "New risk percentile", "Effect"], widths, bold=True)
        for r in clear:
            table_row([r["Change"], f"{r['New risk percentile']:.0%}",
                       f"{r['Effect'] * 100:+.0f} pts"], widths)
    else:
        line("None of the tested single changes had a clear effect on this hospital's risk.")

    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(90)
    pdf.multi_cell(0, 3.8, pdf_text(
        "Source: CMS Hospital Provider Cost Reports (HCRIS), FY2015-2022. Model: XGBoost trained on "
        "2015-2021 reports to predict a negative total margin or exit the following year. Risk percentile "
        "ranks this hospital against all 4,536 scored hospitals and is not a probability. Values are capped "
        "at the 1st and 99th percentile. Days cash on hand counts cash only, not investments. "
        "This is a screening estimate, not a verdict."
    ))
    return bytes(pdf.output())


with summary_box:
    summary_text = st.session_state.get(f"summary_{ccn}")
    st.download_button(
        "Download one-page PDF report",
        data=build_pdf(summary_text),
        file_name=f"hospital_risk_report_{ccn}.pdf",
        mime="application/pdf",
        key=f"pdf_{ccn}",
    )
    if not summary_text:
        st.caption("Tip: write the AI summary first to include it in the PDF.")