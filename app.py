"""AI-Based Customer Feedback Analysis: Streamlit dashboard.

Run:  streamlit run app.py
"""
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import ui
from src.complaints import CATEGORY_KEYWORDS, categorize_complaint, categorize_many, top_terms
from src.predict import LIMITATIONS, MODEL_PATH, ModelLoadError, load_model, predict_dataframe, predict_sentiment
from src.preprocessing import DataValidationError, prepare_training_dataframe, read_csv_safe
from src.train import REAL_PATH, ROOT, SAMPLE_PATH, run_training

ORDER = ui.ORDER
COLORS = ui.SENTIMENT_COLORS
RESULTS = ROOT / "results"
CATEGORIES = list(CATEGORY_KEYWORDS) + ["Other"]
EXAMPLES = {
    "😊 Positive": "Excellent quality and the support team was friendly and quick to help.",
    "😐 Neutral": "The product is okay, average quality and nothing special.",
    "😞 Negative": "The delivery was late and the box was damaged. Support never replied.",
}
PAGES = [
    ("Home Dashboard", ":material/dashboard:"),
    ("Live Prediction", ":material/bolt:"),
    ("Bulk CSV Analysis", ":material/upload_file:"),
    ("Review Analytics", ":material/bar_chart:"),
    ("Complaint Analysis", ":material/report_problem:"),
    ("Model Comparison", ":material/model_training:"),
]

st.set_page_config(page_title="Customer Feedback Analysis", page_icon="💬", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()


# ------------------------------------------------------------------ data / model helpers
@st.cache_resource(show_spinner="Loading model...")
def get_model():
    """Load the saved model; if it is missing or incompatible, retrain it once on the bundled data."""
    try:
        return load_model(MODEL_PATH)
    except ModelLoadError:
        try:
            run_training(verbose=False)
            return load_model(MODEL_PATH)
        except Exception as exc:  # noqa: BLE001 - show any training problem in the UI
            raise ModelLoadError(f"Could not load or train the model ({exc}). Run: python -m src.train")


def try_model():
    try:
        return get_model()
    except ModelLoadError as exc:
        st.error(str(exc))
        return None


def need_model():
    bundle = try_model()
    if bundle is None:
        st.stop()
    return bundle


@st.cache_data
def get_reference_data():
    """Labelled dataset used for training (real if present, else the demo sample)."""
    path = REAL_PATH if REAL_PATH.exists() else SAMPLE_PATH
    return prepare_training_dataframe(read_csv_safe(path)), path.name


def read_json(name):
    p = RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def read_comparison():
    p = RESULTS / "model_comparison.csv"
    return pd.read_csv(p) if p.exists() else None


def current_data():
    """Latest bulk analysis if available, else the labelled reference dataset.

    Returns (DataFrame with a `label` column, description, is_uploaded).
    """
    if "analyzed" in st.session_state:
        df = st.session_state["analyzed"].rename(columns={"predicted_sentiment": "label"})
        return df, f"{st.session_state.get('analyzed_name', 'uploaded file')} (predicted labels)", True
    df, name = get_reference_data()
    return df.rename(columns={"sentiment": "label"}), f"{name} (dataset labels)", False


def sentiment_counts(df):
    c = df["label"].value_counts()
    return {s: int(c.get(s, 0)) for s in ORDER}


def pct(n, total):
    return f"{100 * n / total:.1f}%" if total else "0.0%"


def counts_frame(df):
    counts = sentiment_counts(df)
    out = pd.DataFrame({"Sentiment": ORDER, "Count": [counts[s] for s in ORDER]})
    out["Percent"] = 100 * out["Count"] / max(out["Count"].sum(), 1)
    return out


def donut(df, key, title="Sentiment distribution"):
    cf = counts_frame(df)
    fig = px.pie(cf, names="Sentiment", values="Count", hole=0.58, color="Sentiment", color_discrete_map=COLORS,
                 title=title, category_orders={"Sentiment": ORDER})
    fig.update_traces(textinfo="percent", sort=False)
    ui.show(fig, key=key)


def trend_fig(df, title="Feedback trend by month"):
    """Monthly line chart, or None when there is no usable date column."""
    if "date" not in df.columns or not df["date"].notna().any():
        return None
    t = df.dropna(subset=["date"]).copy()
    t["month"] = t["date"].dt.to_period("M").dt.to_timestamp()
    trend = t.groupby(["month", "label"]).size().reset_index(name="Count")
    if trend["month"].nunique() < 2:
        return None
    return px.line(trend, x="month", y="Count", color="label", markers=True, color_discrete_map=COLORS,
                   category_orders={"label": ORDER}, title=title, labels={"month": "Month", "label": "Sentiment"})


def selected_metrics():
    """Test-set metrics of the selected model (first row of model_comparison.csv)."""
    comp, summary = read_comparison(), read_json("summary.json")
    if comp is None or comp.empty:
        return None
    if summary:
        for _, r in comp.iterrows():
            if f"{r['Model']} ({r['Variant']})" == summary.get("selected_model"):
                return r
    return comp.iloc[0]


def sample_notice():
    summary = read_json("summary.json")
    if summary and summary.get("is_sample_data"):
        st.info("The model was trained on the small **sample** dataset, so figures are for demonstration only. "
                "See the README to train on a real dataset.")


def go_to(page_name):
    st.session_state["page"] = page_name


def set_example(text):
    st.session_state["single_text"] = text


def clear_upload():
    for k in ("analyzed", "analyzed_name"):
        st.session_state.pop(k, None)


# ------------------------------------------------------------------ sidebar
st.session_state.setdefault("page", PAGES[0][0])
with st.sidebar:
    st.markdown("<div class='brand'><div class='brand-logo'>💬</div><div><div class='brand-name'>Feedback Analyzer</div>"
                "<div class='brand-sub'>AI-based sentiment dashboard</div></div></div>", unsafe_allow_html=True)
    st.markdown("<div class='side-label'>Navigation</div>", unsafe_allow_html=True)
    for name, icon in PAGES:
        st.button(name, icon=icon, key=f"nav_{name}", width="stretch", on_click=go_to, args=(name,),
                  type="primary" if st.session_state["page"] == name else "secondary")

    st.markdown("<div class='side-label'>Model</div>", unsafe_allow_html=True)
    sm, summ = selected_metrics(), read_json("summary.json")
    if sm is not None and summ:
        st.markdown(f"<div class='side-card'><b>{summ['selected_model']}</b><br>"
                    f"Accuracy {sm['Accuracy']:.1%} · Macro-F1 {sm['F1_macro']:.1%}<br>"
                    f"<span class='note'>Data: {summ['data_source']}"
                    f"{' (sample)' if summ.get('is_sample_data') else ''}</span></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='side-card'>No trained model results yet.<br>"
                    "<span class='note'>Run <code>python -m src.train</code></span></div>", unsafe_allow_html=True)

    st.markdown("<div class='side-label'>Data in use</div>", unsafe_allow_html=True)
    _, src_desc, is_up = current_data()
    st.markdown(f"<div class='side-card'>{src_desc}</div>", unsafe_allow_html=True)
    if is_up:
        st.button("Reset to dataset", icon=":material/restart_alt:", on_click=clear_upload, width="stretch")
    st.caption("Sentiment classes: Positive · Neutral · Negative")

page = st.session_state["page"]


# ------------------------------------------------------------------ pages
def page_home():
    ui.page_header("Customer Feedback Dashboard",
                   "Sentiment, complaints and model performance at a glance.")
    sample_notice()
    df, src, _ = current_data()
    st.caption(f"Statistics based on: {src}")
    total, counts = len(df), sentiment_counts(df)
    sm = selected_metrics()
    ui.kpi_row([
        dict(label="Total feedback", value=f"{total:,}", sub="analyzed reviews", color=ui.PRIMARY, icon="🗂️"),
        dict(label="Positive", value=pct(counts["Positive"], total), sub=f"{counts['Positive']:,} reviews",
             color=COLORS["Positive"], icon="😊"),
        dict(label="Neutral", value=pct(counts["Neutral"], total), sub=f"{counts['Neutral']:,} reviews",
             color=COLORS["Neutral"], icon="😐"),
        dict(label="Negative", value=pct(counts["Negative"], total), sub=f"{counts['Negative']:,} reviews",
             color=COLORS["Negative"], icon="😞"),
        dict(label="Model accuracy", value=f"{sm['Accuracy']:.1%}" if sm is not None else "n/a",
             sub="on held-out test set", color="#7C3AED", icon="🎯"),
    ])
    st.write("")

    c1, c2 = st.columns([1, 1.5])
    with c1:
        donut(df, key="home_donut")
    with c2:
        fig = trend_fig(df)
        if fig is None:
            cf = counts_frame(df)
            fig = px.bar(cf, x="Sentiment", y="Count", color="Sentiment", color_discrete_map=COLORS,
                         title="Sentiment counts (no multi-month date data for a trend)")
            ui.show(fig, key="home_bar", legend=False)
        else:
            ui.show(fig, key="home_trend")

    c3, c4 = st.columns([1, 1.5])
    with c3:
        with st.container(border=True):
            ui.panel_title("Live sentiment check", "Type a review and press Enter.")
            bundle = try_model()
            quick = st.text_input("Feedback", key="quick_text", label_visibility="collapsed",
                                  placeholder="e.g. Fast delivery and great quality!")
            if bundle is not None and quick.strip():
                try:
                    r = predict_sentiment(quick, bundle)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    conf = f" · confidence {r['confidence']:.0%}" if r["confidence"] is not None else ""
                    st.markdown(f"{ui.badge(r['sentiment'])}<span class='note'>{conf}</span>", unsafe_allow_html=True)
            st.button("Open full analysis →", key="home_to_live", on_click=go_to, args=("Live Prediction",))
    with c4:
        neg = df[df["label"] == "Negative"]
        if neg.empty:
            with st.container(border=True):
                ui.panel_title("Complaint categories")
                st.info("No negative feedback in the current data.")
        else:
            cc = pd.Series(categorize_many(neg["text"])).value_counts().reindex(CATEGORIES).fillna(0).reset_index()
            cc.columns = ["Category", "Count"]
            fig = px.bar(cc, x="Count", y="Category", orientation="h", title="Top complaint categories",
                         color_discrete_sequence=[COLORS["Negative"]]).update_yaxes(autorange="reversed")
            ui.show(fig, key="home_cats", height=260, legend=False)

    st.markdown("#### Recent feedback")
    recent = df.copy()
    if "date" in recent.columns and recent["date"].notna().any():
        recent = recent.sort_values("date", ascending=False)
    cols = [c for c in ["date", "text", "label"] if c in recent.columns]
    recent = recent[cols].head(8).rename(columns={"date": "Date", "text": "Review", "label": "Sentiment"})
    st.dataframe(ui.color_sentiment_cells(recent.style, ["Sentiment"]), width="stretch", hide_index=True)


def page_live():
    ui.page_header("Live Prediction", "Analyze a single piece of customer feedback instantly.")
    bundle = need_model()
    left, right = st.columns([1.1, 1])
    with left:
        with st.container(border=True):
            ui.panel_title("Customer feedback", "The prediction updates when you click outside the box or press Ctrl+Enter.")
            st.text_area("Enter customer feedback", key="single_text", height=170, label_visibility="collapsed",
                         placeholder="e.g. The delivery was late and the box was damaged.")
            st.markdown("<div class='note'>Try an example:</div>", unsafe_allow_html=True)
            ex_cols = st.columns(len(EXAMPLES))
            for col, (label, text) in zip(ex_cols, EXAMPLES.items()):
                col.button(label, key=f"ex_{label}", on_click=set_example, args=(text,), width="stretch")
    text = st.session_state.get("single_text", "")
    with right:
        if not text.strip():
            with st.container(border=True):
                ui.panel_title("Prediction")
                st.info("Enter feedback or pick an example to see the predicted sentiment.")
            return
        try:
            r = predict_sentiment(text, bundle)
        except ValueError as exc:
            with st.container(border=True):
                ui.panel_title("Prediction")
                st.warning(str(exc))
            return
        s = r["sentiment"]
        st.markdown(
            f"<div class='result-box' style='border-left:6px solid {COLORS.get(s, '#64748B')}'>"
            f"<div class='note'>Predicted sentiment</div>"
            f"<div class='result-sentiment' style='color:{COLORS.get(s, '#0F172A')}'>{ui.SENTIMENT_ICONS.get(s, '')} {s}</div>"
            f"<div class='note'>Model: {r['model_name']}</div></div>", unsafe_allow_html=True)
        if s == "Negative":
            st.markdown(f"**Likely complaint category:** {categorize_complaint(text)} "
                        "<span class='note'>(keyword rules)</span>", unsafe_allow_html=True)

    if r["probabilities"]:
        g1, g2 = st.columns([1, 1.6])
        with g1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=r["confidence"] * 100, number={"suffix": "%"},
                title={"text": "Model confidence"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS.get(s, ui.PRIMARY)},
                       "bgcolor": "#F1F5F9", "borderwidth": 0}))
            ui.show(gauge, key="live_gauge", height=280, legend=False)
        with g2:
            order = [x for x in ORDER if x in r["probabilities"]]
            pdf = pd.DataFrame({"Sentiment": order, "Probability": [r["probabilities"][x] for x in order]})
            fig = px.bar(pdf, x="Sentiment", y="Probability", color="Sentiment", color_discrete_map=COLORS,
                         range_y=[0, 1], text=pdf["Probability"].map("{:.1%}".format), title="Predicted probabilities")
            ui.show(fig, key="live_probs", height=280, legend=False)
    else:
        st.info(f"The selected model ({r['model_name']}) does not provide probabilities, so no confidence is shown.")
    st.caption(f"⚠️ {LIMITATIONS}")


def process_upload(raw, bundle, name):
    result = predict_dataframe(raw, bundle)
    st.session_state["analyzed"] = result
    st.session_state["analyzed_name"] = name
    st.success(f"Analyzed {len(result)} unique, non-empty reviews (from {len(raw)} rows).")


def page_bulk():
    ui.page_header("Bulk CSV Analysis", "Upload a CSV of reviews to classify every row at once.")
    bundle = need_model()
    with st.container(border=True):
        ui.panel_title("1. Upload your file",
                       "Needs a review column (text, review, feedback, comment, ...). An optional date column enables trend charts.")
        up = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
        b1, b2, _ = st.columns([1, 1, 2])
        use_sample = b1.button("Try the sample file", icon=":material/science:", width="stretch")
        b2.download_button("Download template", SAMPLE_PATH.read_bytes(), "feedback_template.csv", "text/csv",
                           icon=":material/download:", width="stretch")
    try:
        if up is not None:
            process_upload(read_csv_safe(up), bundle, up.name)
        elif use_sample:
            process_upload(read_csv_safe(SAMPLE_PATH), bundle, SAMPLE_PATH.name)
    except DataValidationError as exc:
        st.error(str(exc))

    if "analyzed" not in st.session_state:
        st.info("Upload a CSV (or try the sample file) to see predictions, charts and a downloadable result.")
        return
    res = st.session_state["analyzed"]
    counts = res["predicted_sentiment"].value_counts()
    total = len(res)
    st.write("")
    cards = [dict(label="Reviews analyzed", value=f"{total:,}", sub=st.session_state.get("analyzed_name", ""),
                  color=ui.PRIMARY, icon="🗂️")]
    for s in ORDER:
        cards.append(dict(label=s, value=pct(int(counts.get(s, 0)), total), sub=f"{int(counts.get(s, 0)):,} reviews",
                          color=COLORS[s], icon=ui.SENTIMENT_ICONS[s]))
    ui.kpi_row(cards)
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        donut(res.rename(columns={"predicted_sentiment": "label"}), key="bulk_donut", title="Predicted sentiment")
    with c2:
        if "confidence" in res.columns:
            fig = px.histogram(res, x="confidence", nbins=20, color="predicted_sentiment", color_discrete_map=COLORS,
                               title="Prediction confidence", labels={"confidence": "Confidence", "predicted_sentiment": "Sentiment"})
            ui.show(fig, key="bulk_conf")
        else:
            fig = px.bar(counts_frame(res.rename(columns={"predicted_sentiment": "label"})), x="Sentiment", y="Count",
                         color="Sentiment", color_discrete_map=COLORS, title="Predicted counts")
            ui.show(fig, key="bulk_counts", legend=False)

    st.markdown("#### Results")
    f1, f2 = st.columns([1, 1])
    chosen = f1.multiselect("Filter by sentiment", ORDER, default=ORDER, key="bulk_filter")
    query = f2.text_input("Search reviews", key="bulk_search", placeholder="Type a word...")
    view = res[res["predicted_sentiment"].isin(chosen)]
    if query.strip():
        view = view[view["text"].str.contains(query.strip(), case=False, na=False, regex=False)]
    show = view.drop(columns=[c for c in ["clean_text", "sentiment"] if c in view.columns])
    disp = show.rename(columns={"text": "Review", "predicted_sentiment": "Predicted sentiment",
                                "confidence": "Confidence", "date": "Date"})
    styler = ui.color_sentiment_cells(disp.style, ["Predicted sentiment"])
    if "Confidence" in disp.columns:
        styler = styler.format({"Confidence": "{:.1%}"})
    st.caption(f"Showing {len(disp):,} of {total:,} reviews")
    st.dataframe(styler, width="stretch", hide_index=True)
    st.download_button("Download analyzed CSV", res.drop(columns=[c for c in ["clean_text", "sentiment"] if c in res.columns])
                       .to_csv(index=False).encode("utf-8"), "analyzed_feedback.csv", "text/csv",
                       icon=":material/download:", type="primary")


def page_analytics():
    ui.page_header("Review Analytics", "Explore sentiment distribution, trends and the words customers use.")
    df, src, _ = current_data()
    st.caption(f"Based on: {src}")
    f1, f2 = st.columns(2)
    sel = f1.multiselect("Sentiment", ORDER, default=ORDER, key="an_sent")
    view = df[df["label"].isin(sel)]
    if "date" in df.columns and df["date"].notna().any():
        lo, hi = df["date"].min().date(), df["date"].max().date()
        rng = f2.date_input("Date range", value=(lo, hi), min_value=lo, max_value=hi, key="an_dates")
        if isinstance(rng, (tuple, list)) and len(rng) == 2:
            keep = view["date"].isna() | ((view["date"].dt.date >= rng[0]) & (view["date"].dt.date <= rng[1]))
            view = view[keep]
    if view.empty:
        st.warning("No reviews match the current filters.")
        return
    total, counts = len(view), sentiment_counts(view)
    net = 100 * (counts["Positive"] - counts["Negative"]) / total
    words = view["text"].astype(str).str.split().str.len()
    top = max(counts, key=counts.get)
    ui.kpi_row([
        dict(label="Reviews in view", value=f"{total:,}", sub="after filters", color=ui.PRIMARY, icon="🗂️"),
        dict(label="Net sentiment", value=f"{net:+.1f}", sub="% positive minus % negative",
             color=COLORS["Positive"] if net >= 0 else COLORS["Negative"], icon="📈"),
        dict(label="Most common", value=top, sub=pct(counts[top], total) + " of reviews", color=COLORS[top],
             icon=ui.SENTIMENT_ICONS[top]),
        dict(label="Avg. review length", value=f"{words.mean():.1f}", sub="words per review", color="#7C3AED", icon="📝"),
    ])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        donut(view, key="an_donut")
    with c2:
        cf = counts_frame(view)
        fig = px.bar(cf, x="Sentiment", y="Percent", color="Sentiment", color_discrete_map=COLORS,
                     title="Sentiment percentage", text=cf["Percent"].round(1).map("{}%".format))
        ui.show(fig, key="an_pct", legend=False)
    fig = trend_fig(view)
    if fig is not None:
        ui.show(fig, key="an_trend")
    else:
        st.info("No multi-month date column found, so the trend chart is hidden.")

    c3, c4 = st.columns([1, 1])
    with c3:
        lens = view.assign(Words=words, Sentiment=view["label"])
        fig = px.box(lens, x="Sentiment", y="Words", color="Sentiment", color_discrete_map=COLORS,
                     category_orders={"Sentiment": ORDER}, title="Review length by sentiment")
        ui.show(fig, key="an_len", legend=False)
    with c4:
        st.markdown("**Most common words by sentiment**")
        tabs = st.tabs(ORDER)
        for tab, s in zip(tabs, ORDER):
            with tab:
                terms = top_terms(view.loc[view["label"] == s, "text"], n=10)
                if terms.empty:
                    st.caption("No reviews for this sentiment in the current view.")
                else:
                    fig = px.bar(terms.iloc[::-1], x="count", y="term", orientation="h",
                                 color_discrete_sequence=[COLORS[s]]).update_layout(title=None)
                    ui.show(fig, key=f"an_terms_{s}", height=300, legend=False)


def page_complaints():
    ui.page_header("Customer Complaint Analysis", "What unhappy customers are talking about.")
    df, src, _ = current_data()
    st.caption(f"Based on negative feedback in: {src}")
    st.info("Complaint categories are assigned by a **keyword-matching rule set** (see `src/complaints.py`), "
            "not by a trained model. Reviews matching no keyword are labelled *Other*; reviews mentioning several "
            "topics take the category with the most keyword matches.")
    neg = df[df["label"] == "Negative"]
    if neg.empty:
        st.warning("No negative feedback available.")
        return
    cats = neg.assign(Category=categorize_many(neg["text"]))
    cc = cats["Category"].value_counts().reindex(CATEGORIES).fillna(0).reset_index()
    cc.columns = ["Category", "Count"]
    top_cat = cc.sort_values("Count", ascending=False).iloc[0]
    ui.kpi_row([
        dict(label="Negative reviews", value=f"{len(neg):,}", sub=pct(len(neg), len(df)) + " of all feedback",
             color=COLORS["Negative"], icon="😞"),
        dict(label="Top complaint", value=str(top_cat["Category"]), sub=f"{int(top_cat['Count'])} reviews",
             color="#F97316", icon="⚠️"),
        dict(label="Categorised", value=pct(int((cats['Category'] != 'Other').sum()), len(cats)),
             sub="matched a keyword rule", color=ui.PRIMARY, icon="🏷️"),
    ])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        terms = top_terms(neg["text"], n=15)
        fig = px.bar(terms.iloc[::-1], x="count", y="term", orientation="h", title="Most common words / phrases",
                     color_discrete_sequence=[COLORS["Negative"]])
        ui.show(fig, key="cp_terms", height=420, legend=False)
    with c2:
        fig = px.pie(cc[cc["Count"] > 0], names="Category", values="Count", hole=0.55, title="Complaint categories",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        ui.show(fig, key="cp_cats", height=420)
    st.markdown("#### Complaint reviews")
    pick = st.selectbox("Category", ["All categories"] + CATEGORIES, key="cp_pick")
    shown = cats if pick == "All categories" else cats[cats["Category"] == pick]
    st.caption(f"{len(shown):,} complaint(s)")
    st.dataframe(shown[["text", "Category"]].rename(columns={"text": "Review"}), width="stretch", hide_index=True)


def cm_fig(matrix, labels, title, normalize):
    m = np.array(matrix, dtype=float)
    if normalize:
        m = m / np.clip(m.sum(axis=1, keepdims=True), 1, None)
    fig = px.imshow(m, x=labels, y=labels, text_auto=".0%" if normalize else True, color_continuous_scale="Blues",
                    aspect="auto", labels=dict(x="Predicted", y="Actual", color="Share" if normalize else "Count"),
                    title=title)
    fig.update_layout(coloraxis_showscale=False)
    return fig


def page_models():
    ui.page_header("Machine Learning Model Comparison", "Naive Bayes, Logistic Regression, Linear SVM and Random Forest on one split.")
    comp, summary = read_comparison(), read_json("summary.json")
    if comp is None:
        st.error("No results found. Train first with: `python -m src.train`")
        st.stop()
    if summary:
        if summary.get("is_sample_data"):
            st.warning("Results come from the tiny **sample** dataset (the test set is only a handful of reviews): "
                       "demonstration only, not evidence of real-world performance.")
        sm = selected_metrics()
        ui.kpi_row([
            dict(label="Selected model", value=summary["selected_model"].split(" (")[0],
                 sub=f"by {summary['selection_metric']}", color=ui.PRIMARY, icon="🏆"),
            dict(label="Accuracy", value=f"{sm['Accuracy']:.1%}", sub="test set", color=COLORS["Positive"], icon="🎯"),
            dict(label="Macro F1", value=f"{sm['F1_macro']:.1%}", sub="test set", color="#7C3AED", icon="📐"),
            dict(label="Gain vs baseline", value=f"{summary['improvement_F1_macro_points']:+.2f} pts",
                 sub="macro-F1, test set", color="#F97316", icon="📈"),
            dict(label="Train / test", value=f"{summary['n_train']} / {summary['n_test']}", sub=summary["data_source"],
                 color="#0EA5E9", icon="🧪"),
        ])
        st.write("")
    comp = comp.copy()
    comp["Name"] = comp["Model"] + " (" + comp["Variant"] + ")"
    t1, t2, t3 = st.tabs(["Metrics", "Confusion matrices", "Classification reports"])

    with t1:
        metric_cols = ["Accuracy", "Precision_macro", "Recall_macro", "F1_macro", "F1_weighted"]
        table = comp.drop(columns=["Best_params", "Name"])
        fmt = {c: "{:.3f}" for c in metric_cols}
        if "Train_seconds" in table.columns:
            fmt["Train_seconds"] = "{:.2f}"
        st.dataframe(table.style.format(fmt).highlight_max(subset=metric_cols, color="#DCFCE7"),
                     width="stretch", hide_index=True)
        long = comp.melt(id_vars="Name", value_vars=["Accuracy", "Precision_macro", "Recall_macro", "F1_macro"],
                         var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Name", y="Score", color="Metric", barmode="group", range_y=[0, 1],
                     title="Metric comparison", labels={"Name": "Model"},
                     color_discrete_sequence=["#2563EB", "#60A5FA", "#7C3AED", "#0EA5E9"])
        ui.show(fig, key="mc_metrics", height=400)
        if "Train_seconds" in comp.columns:
            fig = px.bar(comp, x="Name", y="Train_seconds", title="Training time (seconds)",
                         labels={"Name": "Model", "Train_seconds": "Seconds"}, color_discrete_sequence=[ui.PRIMARY])
            ui.show(fig, key="mc_time", height=300, legend=False)

    cms, reports = read_json("confusion_matrices.json"), read_json("classification_reports.json")
    with t2:
        if not cms:
            st.info("No confusion matrices found. Run `python -m src.train`.")
        else:
            labels = cms["labels"]
            norm = st.toggle("Show row percentages instead of counts", value=False)
            keys = list(cms["matrices"])
            for i in range(0, len(keys), 2):
                cols = st.columns(2)
                for col, key in zip(cols, keys[i:i + 2]):
                    with col:
                        ui.show(cm_fig(cms["matrices"][key], labels, key, norm), key=f"cm_{key}", height=360, legend=False)
    with t3:
        if not reports:
            st.info("No classification reports found. Run `python -m src.train`.")
        else:
            keys = list(reports)
            default = keys.index(summary["selected_model"]) if summary and summary.get("selected_model") in keys else 0
            key = st.selectbox("Model", keys, index=default)
            st.dataframe(pd.DataFrame(reports[key]).T.round(3), width="stretch")


{
    "Home Dashboard": page_home,
    "Live Prediction": page_live,
    "Bulk CSV Analysis": page_bulk,
    "Review Analytics": page_analytics,
    "Complaint Analysis": page_complaints,
    "Model Comparison": page_models,
}[page]()
