"""DevMatch AI - Streamlit app.

Run from the project root:
    streamlit run app.py
"""
import json
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# On Streamlit Community Cloud the GitHub token comes from the app secrets.
# Locally it is read from the .env file by src/predict.py.
try:
    if "GITHUB_TOKEN" in st.secrets:
        os.environ["GITHUB_TOKEN"] = st.secrets["GITHUB_TOKEN"]
except Exception:
    pass

from src.predict import model, build_features, fetch_repo, HEADERS  # noqa: E402

st.set_page_config(page_title="DevMatch AI", layout="wide")

TRAIN_MIN_STARS, TRAIN_MAX_STARS = 50, 10000
LANGUAGES = ["Python", "JavaScript", "Java", "TypeScript", "C++", "Go", "Rust", "C#"]
GREEN, RED, INDIGO, AMBER, CYAN = "#16a34a", "#dc2626", "#4f46e5", "#f59e0b", "#06b6d4"

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
.hero {background: linear-gradient(120deg, #4f46e5, #06b6d4); padding: 28px 32px;
       border-radius: 16px; color: white; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.3rem; color: white;}
.hero p {margin: 6px 0 0 0; opacity: .92; font-size: 1.05rem;}
.card {background: #f8fafc; border: 1px solid #e2e8f0; border-left: 6px solid #4f46e5;
       padding: 14px 18px; border-radius: 12px; margin-bottom: 10px;}
.card .label {color: #64748b; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em;}
.card .value {color: #0f172a; font-size: 1.6rem; font-weight: 700;}
.verdict {padding: 18px 22px; border-radius: 14px; font-size: 1.25rem; font-weight: 600; margin-bottom: 14px;}
.verdict.good {background: #dcfce7; color: #166534; border: 1px solid #86efac;}
.verdict.bad {background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="hero"><h1>DevMatch AI</h1>'
    '<p>Discover beginner-friendly open-source projects with a Scikit-learn model.</p></div>',
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ helpers
def card(label, value, color=INDIGO):
    return (f'<div class="card" style="border-left-color:{color}">'
            f'<div class="label">{label}</div><div class="value">{value}</div></div>')


def parse_repo_name(text):
    """Accepts 'owner/repo' or a full GitHub URL and returns 'owner/repo'."""
    text = text.strip().rstrip("/")
    m = re.search(r"github\.com/([^/\s]+)/([^/\s#?]+)", text)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if re.fullmatch(r"[\w.-]+/[\w.-]+", text):
        return text
    return None


def gauge(prob):
    color = GREEN if prob >= 0.5 else RED
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%"},
        title={"text": "Beginner-friendly score"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [{"range": [0, 50], "color": "#fee2e2"},
                      {"range": [50, 100], "color": "#dcfce7"}],
            "threshold": {"line": {"color": "#0f172a", "width": 3},
                          "thickness": 0.8, "value": 50},
        },
    ))
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=70, b=10))
    return fig


@st.cache_data(ttl=600, show_spinner=False)
def search_repos(language, lo, hi, page):
    q = f"language:{language} stars:{lo}..{hi} fork:false archived:false pushed:>2024-01-01"
    params = {"q": q, "sort": "updated", "order": "desc", "per_page": 50, "page": page}
    r = requests.get("https://api.github.com/search/repositories",
                     headers=HEADERS, params=params, timeout=30)
    r.raise_for_status()
    return r.json().get("items", [])


@st.cache_data
def load_training_data():
    try:
        df = pd.read_csv("data/raw/repos_raw.csv")
    except FileNotFoundError:
        return None
    df["Beginner-friendly"] = df["good_first_issue_count"].ge(1).map({True: "Yes", False: "No"})
    return df


def load_metrics():
    """Test-set metrics written by the evaluation notebook."""
    path = os.path.join("models", "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


with st.sidebar:
    st.header("About")
    st.write(
        "A Random Forest pipeline (Scikit-learn) trained on 1200 public GitHub "
        "repositories predicts whether a repo is beginner-friendly, meaning it has "
        "open 'good first issue' issues."
    )
    st.write("Training range: repos with 50 to 10,000 stars.")
    st.write("Predictions outside this range are not reliable.")

tab1, tab2, tab3 = st.tabs(["Check a repo", "Discover repos", "Insights"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    st.subheader("Is this repository beginner-friendly?")
    text = st.text_input("GitHub repo (owner/repo or full URL)", placeholder="owner/repo")

    if st.button("Predict", type="primary") and text:
        name = parse_repo_name(text)
        if name is None:
            st.error("Please use the format owner/repo or paste a GitHub URL.")
        else:
            try:
                repo = fetch_repo(name)
                X = build_features(repo)
                prob = float(model.predict_proba(X)[0][1])

                st.markdown(f"### {repo['full_name']}")
                if repo.get("description"):
                    st.caption(repo["description"])

                c1, c2, c3, c4 = st.columns(4)
                c1.markdown(card("Stars", f"{repo['stargazers_count']:,}", AMBER), unsafe_allow_html=True)
                c2.markdown(card("Forks", f"{repo['forks_count']:,}", CYAN), unsafe_allow_html=True)
                c3.markdown(card("Open issues", f"{repo['open_issues_count']:,}", RED), unsafe_allow_html=True)
                c4.markdown(card("Language", repo.get("language") or "n/a", INDIGO), unsafe_allow_html=True)

                left, right = st.columns([1, 1])
                with left:
                    st.plotly_chart(gauge(prob), use_container_width=True)
                with right:
                    if prob >= 0.5:
                        st.markdown(
                            f'<div class="verdict good">Likely beginner-friendly '
                            f'({prob * 100:.0f}% confidence)</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(
                            f'<div class="verdict bad">Probably not beginner-friendly '
                            f'({prob * 100:.0f}% score)</div>', unsafe_allow_html=True)

                    if not (TRAIN_MIN_STARS <= repo["stargazers_count"] <= TRAIN_MAX_STARS):
                        st.warning(
                            "This repo is outside the star range the model was trained on "
                            "(50 to 10,000), so the prediction may be unreliable."
                        )

                    label_url = (repo["html_url"]
                                 + "/issues?q=is%3Aopen+label%3A%22good+first+issue%22")
                    st.markdown(f"[Open the repo]({repo['html_url']})")
                    st.markdown(f"[See its 'good first issue' list]({label_url})")
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code == 404:
                    st.error(f"Repository '{name}' was not found.")
                else:
                    st.error(f"GitHub API error: {e}")
            except Exception as e:
                st.error(f"Something went wrong: {e}")

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.subheader("Find beginner-friendly repositories")
    col1, col2, col3 = st.columns([1, 2, 1])
    language = col1.selectbox("Language", LANGUAGES)
    lo, hi = col2.slider("Stars range", TRAIN_MIN_STARS, TRAIN_MAX_STARS, (100, 3000), step=50)
    page = col3.number_input("Page", min_value=1, max_value=10, value=1, step=1)

    if st.button("Search", type="primary"):
        try:
            with st.spinner("Searching GitHub and scoring repositories..."):
                items = search_repos(language, lo, hi, int(page))
            if not items:
                st.warning("No repositories found. Try a different range.")
            else:
                X = pd.concat([build_features(it) for it in items], ignore_index=True)
                probs = model.predict_proba(X)[:, 1]
                out = pd.DataFrame({
                    "Name": [it["full_name"] for it in items],
                    "Repository": [it["html_url"] for it in items],
                    "Description": [it.get("description") or "" for it in items],
                    "Stars": [it["stargazers_count"] for it in items],
                    "Open issues": [it["open_issues_count"] for it in items],
                    "Beginner score": (probs * 100).round(0),
                }).sort_values("Beginner score", ascending=False).reset_index(drop=True)

                m1, m2, m3 = st.columns(3)
                m1.markdown(card("Repos scored", len(out), INDIGO), unsafe_allow_html=True)
                m2.markdown(card("Avg beginner score", f"{out['Beginner score'].mean():.0f}%", AMBER),
                            unsafe_allow_html=True)
                m3.markdown(card("Likely beginner-friendly",
                                 int((out['Beginner score'] >= 50).sum()), GREEN),
                            unsafe_allow_html=True)

                ch1, ch2 = st.columns(2)
                top = out.head(10).sort_values("Beginner score")
                fig_bar = px.bar(top, x="Beginner score", y="Name", orientation="h",
                                 color="Beginner score", color_continuous_scale="RdYlGn",
                                 range_color=[0, 100], title="Top 10 matches")
                fig_bar.update_layout(height=420, coloraxis_showscale=False,
                                      yaxis_title=None, margin=dict(l=10, r=10, t=50, b=10))
                ch1.plotly_chart(fig_bar, use_container_width=True)

                fig_sc = px.scatter(out, x="Stars", y="Beginner score", color="Beginner score",
                                    size=(out["Open issues"] + 1), size_max=28,
                                    hover_name="Name", log_x=True,
                                    color_continuous_scale="RdYlGn", range_color=[0, 100],
                                    title="Stars vs beginner score (bubble size = open issues)")
                fig_sc.update_layout(height=420, margin=dict(l=10, r=10, t=50, b=10))
                ch2.plotly_chart(fig_sc, use_container_width=True)

                st.markdown("#### All results (best matches first)")
                st.dataframe(
                    out.drop(columns=["Name"]),
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Repository": st.column_config.LinkColumn(
                            "Repository", display_text=r"https://github.com/(.*)"),
                        "Beginner score": st.column_config.ProgressColumn(
                            "Beginner score", min_value=0, max_value=100, format="%d%%"),
                    },
                )
        except requests.HTTPError as e:
            st.error(f"GitHub API error (maybe rate limit, wait a minute): {e}")
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Model results and dataset insights")

    M = load_metrics()
    data = load_training_data()
    left, right = st.columns(2)

    if M is None:
        st.info("models/metrics.json not found. Run the evaluation notebook to create it.")
    else:
        a, b, c, d = st.columns(4)
        a.markdown(card("Accuracy", f"{M['accuracy']:.3f}", INDIGO), unsafe_allow_html=True)
        b.markdown(card("Precision", f"{M['precision']:.3f}", GREEN), unsafe_allow_html=True)
        c.markdown(card("Recall", f"{M['recall']:.3f}", AMBER), unsafe_allow_html=True)
        d.markdown(card("F1-score", f"{M['f1']:.3f}", CYAN), unsafe_allow_html=True)

        fig_cm = px.imshow(M["confusion_matrix"], text_auto=True, color_continuous_scale="Blues",
                           x=["Not beginner", "Beginner-friendly"],
                           y=["Not beginner", "Beginner-friendly"],
                           labels=dict(x="Predicted", y="Actual", color="Count"),
                           title="Confusion matrix (test set)")
        fig_cm.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
        left.plotly_chart(fig_cm, use_container_width=True)

    if data is None:
        right.info("Training CSV (data/raw/repos_raw.csv) not found, dataset charts are hidden.")
    else:
        cmap = {"Yes": GREEN, "No": RED}
        fig_pie = px.pie(data, names="Beginner-friendly", hole=0.55,
                         color="Beginner-friendly", color_discrete_map=cmap,
                         title="Class balance in the dataset")
        fig_pie.update_layout(height=380, margin=dict(l=10, r=10, t=50, b=10))
        right.plotly_chart(fig_pie, use_container_width=True)

        rate = (data.groupby("language")["good_first_issue_count"]
                    .apply(lambda s: (s >= 1).mean() * 100)
                    .reset_index(name="Beginner-friendly repos (%)")
                    .sort_values("Beginner-friendly repos (%)"))
        l2, r2 = st.columns(2)
        fig_lang = px.bar(rate, x="Beginner-friendly repos (%)", y="language", orientation="h",
                          color="Beginner-friendly repos (%)", color_continuous_scale="Viridis",
                          title="Share of beginner-friendly repos by language")
        fig_lang.update_layout(height=380, coloraxis_showscale=False, yaxis_title=None,
                               margin=dict(l=10, r=10, t=50, b=10))
        l2.plotly_chart(fig_lang, use_container_width=True)

        fig_box = px.box(data, x="Beginner-friendly", y="stars", color="Beginner-friendly",
                         color_discrete_map=cmap, log_y=True,
                         title="Stars distribution (log scale)")
        fig_box.update_layout(height=380, showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
        r2.plotly_chart(fig_box, use_container_width=True)