import json
import os
import re
from html import escape

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import torch

try:
    if "GITHUB_TOKEN" in st.secrets:
        os.environ["GITHUB_TOKEN"] = st.secrets["GITHUB_TOKEN"]
except Exception:
    pass

from src.model import RepoClassifier
from src.predict import HEADERS, build_features, fetch_repo, model

st.set_page_config(page_title="DevMatch AI", page_icon=":material/fork_right:", layout="wide")

MIN_STARS, MAX_STARS = 50, 10000
LANGUAGES = ["Python", "JavaScript", "Java", "TypeScript", "C++", "Go", "Rust", "C#"]
EXAMPLES = ["robotframework/SeleniumLibrary", "wevm/wagmi", "miurla/morphic"]
TEAL, GOLD, INK, MUTED, LINE, BRICK = (
    "#0B6B5B", "#E3A008", "#15282B", "#52686B", "#CFDCD9", "#A63D2F")
NETWORK, FOREST = "PyTorch network", "Random Forest"
MODEL_COLORS = {NETWORK: TEAL, FOREST: GOLD}

st.markdown("""
<style>
.block-container {max-width: 1120px; padding-top: 2.5rem; padding-bottom: 4rem;}
.masthead {background: #0B3B3A; color: #fff; padding: 34px 38px 32px; border-radius: 6px;
  margin-bottom: 14px;}
.masthead .title {font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800;
  font-size: clamp(2rem, 4.5vw, 3.1rem); line-height: 1.05; letter-spacing: -.02em;}
.masthead p {margin: 12px 0 0; max-width: 62ch; font-size: 1.08rem; line-height: 1.55;
  color: #D5E6E2;}
.repo-name {font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
  font-size: 1.75rem; line-height: 1.2; overflow-wrap: anywhere; margin-top: 10px;}
.repo-about {color: #52686B; max-width: 75ch; margin-top: 4px;}
.facts {display: flex; flex-wrap: wrap; gap: 10px 34px; margin: 18px 0 26px;}
.facts span {color: #52686B;}
.facts b {display: block; color: #15282B; font-size: 1.2rem; font-variant-numeric: tabular-nums;}
.verdict {font-size: 1.2rem; font-weight: 600; padding: 14px 18px; border-radius: 6px;}
.verdict.yes {background: #DDF0EA; color: #084C41;}
.verdict.no {background: #F8E4DF; color: #7E2A1F;}
.verdict.split {background: #FCF1D3; color: #6B4A00;}
.scale {margin: 34px 0 10px;}
.scale-row {display: grid; grid-template-columns: 150px 1fr 64px; gap: 16px;
  align-items: center; margin-bottom: 16px;}
.scale-row .who {font-weight: 600;}
.scale-row .pct {font-weight: 700; font-size: 1.25rem; text-align: right;
  font-variant-numeric: tabular-nums;}
.track {position: relative; height: 18px; background: #E4ECEA; border-radius: 3px;}
.track .fill {position: absolute; inset: 0 auto 0 0; border-radius: 3px;}
.track .half {position: absolute; left: 50%; top: -6px; bottom: -6px; width: 2px;
  background: #15282B;}
.scale-note {color: #52686B; font-size: .95rem;}
@media (max-width: 640px) {
  .masthead {padding: 24px 22px;}
  .scale-row {grid-template-columns: 1fr 60px;}
  .scale-row .track {grid-column: 1 / -1; grid-row: 2;}
}
</style>
<div class="masthead">
  <div class="title">DevMatch AI</div>
  <p>Find GitHub projects that welcome new contributors. Two models, a PyTorch neural network
  and a Random Forest, estimate how likely a repository is to have open
  &ldquo;good first issue&rdquo; tasks.</p>
</div>
""", unsafe_allow_html=True)


def parse_repo_name(text):
    text = text.strip().rstrip("/")
    match = re.search(r"github\.com/([^/\s]+)/([^/\s#?]+)", text)
    if match:
        return f"{match.group(1)}/{match.group(2)}"
    if re.fullmatch(r"[\w.-]+/[\w.-]+", text):
        return text
    return None


@st.cache_resource
def load_network():
    saved = torch.load("models/best_model.pth", map_location="cpu", weights_only=True)
    network = RepoClassifier(saved["input_size"], saved["hidden1"], saved["hidden2"],
                             saved["dropout"])
    network.load_state_dict(saved["model_state_dict"])
    network.eval()
    return network, joblib.load("models/preprocessor.joblib")


def network_scores(X):
    network, preprocessor = load_network()
    features = torch.tensor(preprocessor.transform(X), dtype=torch.float32)
    with torch.no_grad():
        return torch.softmax(network(features), dim=1)[:, 1].numpy()


@st.cache_data(ttl=600, show_spinner=False)
def search_repos(language, low, high, page):
    query = f"language:{language} stars:{low}..{high} fork:false archived:false pushed:>2024-01-01"
    response = requests.get(
        "https://api.github.com/search/repositories", headers=HEADERS, timeout=30,
        params={"q": query, "sort": "updated", "order": "desc", "per_page": 50, "page": page})
    response.raise_for_status()
    return response.json().get("items", [])


@st.cache_data
def load_training_data():
    df = pd.read_csv("data/raw/repos_raw.csv")
    df["friendly"] = df["good_first_issue_count"] >= 1
    return df


def load_json(name):
    path = os.path.join("models", name)
    if not os.path.exists(path):
        return None
    with open(path) as file:
        return json.load(file)


def show_api_error(error, name=None):
    status = error.response.status_code if error.response is not None else None
    if status == 404:
        st.error(f"{name} was not found. Check the spelling, or that the repository is public.")
    elif status in (403, 429):
        st.error("GitHub's request limit has been reached. Wait a minute, then try again.")
    elif status == 401:
        st.error("GitHub rejected the access token. Update GITHUB_TOKEN in the app secrets.")
    else:
        st.error(f"GitHub could not complete the request (status {status}). Try again.")


def style_chart(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=16, b=8), plot_bgcolor="#fff",
        paper_bgcolor="#fff", font=dict(family="Instrument Sans, sans-serif", size=14, color=INK),
        legend=dict(orientation="h", y=1.12, x=0, title=None))
    fig.update_xaxes(gridcolor="#E9F0EE", linecolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor="#E9F0EE", linecolor=LINE, zeroline=False)
    return fig


def score_row(name, probability):
    percent = probability * 100
    return (f'<div class="scale-row"><div class="who">{name}</div>'
            f'<div class="track"><div class="fill" style="width:{percent:.1f}%;'
            f'background:{MODEL_COLORS[name]}"></div><div class="half"></div></div>'
            f'<div class="pct">{percent:.0f}%</div></div>')


def show_repo(repo):
    features = build_features(repo)
    forest = float(model.predict_proba(features)[0][1])
    network = float(network_scores(features)[0])

    facts = [("Stars", f"{repo['stargazers_count']:,}"), ("Forks", f"{repo['forks_count']:,}"),
             ("Open issues", f"{repo['open_issues_count']:,}"),
             ("Language", escape(repo.get("language") or "Not set"))]
    st.markdown(
        f'<div class="repo-name">{escape(repo["full_name"])}</div>'
        f'<div class="repo-about">{escape(repo.get("description") or "No description")}</div>'
        '<div class="facts">' + "".join(f"<span>{k}<b>{v}</b></span>" for k, v in facts) + "</div>",
        unsafe_allow_html=True)

    if network >= 0.5 and forest >= 0.5:
        style, text = "yes", "Likely beginner-friendly. Both models agree."
    elif network < 0.5 and forest < 0.5:
        style, text = "no", "Probably not beginner-friendly. Both models agree."
    else:
        winner = "beginner-friendly" if forest >= 0.5 else "not beginner-friendly"
        style = "split"
        text = f"The models disagree. The Random Forest, more accurate in testing, says {winner}."
    st.markdown(
        f'<div class="verdict {style}">{text}</div><div class="scale">'
        + score_row(NETWORK, network) + score_row(FOREST, forest)
        + '<div class="scale-note">Estimated chance of being beginner-friendly. '
          'The dark line marks 50%, where the answer changes.</div></div>',
        unsafe_allow_html=True)

    if not MIN_STARS <= repo["stargazers_count"] <= MAX_STARS:
        st.warning("The models learned from repositories with 50 to 10,000 stars. "
                   "This one is outside that range, so treat the scores with caution.")

    left, right, _ = st.columns([1.3, 1.1, 2])
    left.link_button("See good first issues", type="primary", width="stretch",
                     url=repo["html_url"]
                     + "/issues?q=is%3Aopen+label%3A%22good+first+issue%22")
    right.link_button("Open on GitHub", repo["html_url"], width="stretch")


def check_page():
    st.subheader("Check a repository")
    with st.form("check", border=False):
        field, button = st.columns([5, 1], vertical_alignment="bottom")
        text = field.text_input("Repository name or GitHub link", placeholder="owner/repository")
        submitted = button.form_submit_button("Check", type="primary", width="stretch")

    example = st.pills("Or try one of these", EXAMPLES, key="example")
    if submitted and text:
        st.session_state["checked"] = text
    elif example and example != st.session_state.get("last_example"):
        st.session_state["checked"] = example
    st.session_state["last_example"] = example

    chosen = st.session_state.get("checked")
    if not chosen:
        return
    name = parse_repo_name(chosen)
    if name is None:
        st.error("Enter it as owner/repository, or paste the full GitHub link.")
        return
    try:
        with st.spinner("Reading the repository from GitHub"):
            repo = fetch_repo(name)
        show_repo(repo)
    except requests.HTTPError as error:
        show_api_error(error, name)
    except requests.RequestException:
        st.error("GitHub could not be reached. Check the connection and try again.")


def discover_page():
    st.subheader("Discover projects")
    with st.form("discover", border=False):
        first, second, third, fourth = st.columns([1.2, 2.4, .8, 1], vertical_alignment="bottom")
        language = first.selectbox("Language", LANGUAGES)
        low, high = second.slider("Stars", MIN_STARS, MAX_STARS, (100, 3000), step=50)
        page = third.number_input("Page", 1, 10, 1)
        submitted = fourth.form_submit_button("Find projects", type="primary", width="stretch")

    if not submitted:
        st.caption("Pick a language and a star range. The 50 most recently updated projects "
                   "are scored and ranked for you.")
        return
    try:
        with st.spinner("Searching GitHub and scoring projects"):
            items = search_repos(language, low, high, int(page))
    except requests.HTTPError as error:
        show_api_error(error)
        return
    except requests.RequestException:
        st.error("GitHub could not be reached. Check the connection and try again.")
        return
    if not items:
        st.info("No projects matched. Try a wider star range or an earlier page.")
        return

    features = pd.concat([build_features(item) for item in items], ignore_index=True)
    table = pd.DataFrame({
        "Repository": [item["html_url"] for item in items],
        "Description": [item.get("description") or "" for item in items],
        "Stars": [item["stargazers_count"] for item in items],
        FOREST: (model.predict_proba(features)[:, 1] * 100).round(),
        NETWORK: (network_scores(features) * 100).round(),
    }).sort_values(FOREST, ascending=False).reset_index(drop=True)

    likely = int(((table[FOREST] >= 50) & (table[NETWORK] >= 50)).sum())
    st.markdown(f"**{likely} of {len(table)} projects** are rated beginner-friendly by both "
                "models. The list is ranked by the Random Forest, the more accurate one.")
    bar = {"min_value": 0, "max_value": 100, "format": "%d%%"}
    st.dataframe(table, hide_index=True, width="stretch", height=min(560, 38 + 35 * len(table)), column_config={
        "Repository": st.column_config.LinkColumn(
            width="medium", display_text=r"https://github.com/(.*)"),
        "Description": st.column_config.TextColumn(width="large"),
        "Stars": st.column_config.NumberColumn(format="localized"),
        FOREST: st.column_config.ProgressColumn(color=GOLD, **bar),
        NETWORK: st.column_config.ProgressColumn(color=TEAL, **bar)})


def results_page():
    network, forest = load_json("test_metrics.json"), load_json("metrics.json")
    history, data = load_json("training_history.json"), load_training_data()
    if not (network and forest and history):
        st.info("Results are missing. Run python -m src.train, then python -m src.evaluate.")
        return

    st.subheader("The Random Forest is more accurate")
    st.markdown(f"On 240 repositories neither model had seen, the Random Forest was right "
                f"**{forest['accuracy']:.0%}** of the time and the PyTorch network "
                f"**{network['accuracy']:.0%}**. Tree models often do better on small tables "
                "like this one.")
    names = ["accuracy", "precision", "recall", "f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1 score"]
    fig = go.Figure([
        go.Bar(name=label, x=labels, y=[scores[n] for n in names], marker_color=MODEL_COLORS[label],
               text=[f"{scores[n]:.2f}" for n in names], textposition="outside", cliponaxis=False)
        for label, scores in [(NETWORK, network), (FOREST, forest)]])
    fig.update_layout(barmode="group", bargap=.35)
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(style_chart(fig, 360), width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        best = history["val_loss"].index(min(history["val_loss"])) + 1
        st.subheader("How the network learned")
        st.markdown(f"Validation loss is lowest at epoch {best}. After that the network starts "
                    "to memorise the training data, so the weights from that epoch are kept.")
        epochs = list(range(1, len(history["val_loss"]) + 1))
        fig = go.Figure([
            go.Scatter(name="Training loss", x=epochs, y=history["train_loss"],
                       line=dict(color=MUTED, width=2.5, dash="dot")),
            go.Scatter(name="Validation loss", x=epochs, y=history["val_loss"],
                       line=dict(color=TEAL, width=3))])
        fig.add_vline(x=best, line_color=INK, line_width=1.5, annotation_text=f"Epoch {best}",
                      annotation_position="top right")
        fig.update_xaxes(title="Epoch")
        fig.update_yaxes(title="Loss")
        st.plotly_chart(style_chart(fig, 360), width="stretch")
    with right:
        matrix = network["confusion_matrix"]
        st.subheader("Where the network is right")
        st.markdown(f"It found {matrix[1][1]} of {sum(matrix[1])} beginner-friendly repositories "
                    f"and wrongly suggested {matrix[0][1]} others.")
        fig = px.imshow(matrix, text_auto=True, aspect="auto",
                        color_continuous_scale=["#E8F1EF", TEAL],
                        x=["Not friendly", "Friendly"], y=["Not friendly", "Friendly"],
                        labels=dict(x="Predicted", y="Actual", color="Repositories"))
        fig.update_traces(textfont_size=22)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_chart(fig, 360), width="stretch")

    st.subheader("The data behind the models")
    st.markdown(f"{len(data):,} public repositories in {data['language'].nunique()} languages. "
                f"{data['friendly'].sum()} had an open good first issue and "
                f"{(~data['friendly']).sum()} did not.")
    share = (data.groupby("language")["friendly"].mean() * 100).sort_values()
    fig = go.Figure(go.Bar(x=share.values, y=share.index, orientation="h", marker_color=TEAL,
                           text=[f"{v:.0f}%" for v in share.values], textposition="outside"))
    fig.update_xaxes(title="Beginner-friendly repositories in the dataset", ticksuffix="%",
                     range=[0, 100])
    st.plotly_chart(style_chart(fig, 360), width="stretch")
    st.caption("About half of the repositories were collected with a good first issue filter, so "
               "these shares are higher than on GitHub as a whole.")


check_tab, discover_tab, results_tab = st.tabs(["Check a repository", "Discover projects",
                                                "Model results"])
with check_tab:
    check_page()
with discover_tab:
    discover_page()
with results_tab:
    results_page()
