from datetime import date, timedelta
from functools import wraps
import io
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    PdfReader = None
    HAS_PYPDF = False

STAGES = ("Applied", "Interview", "Selected", "Rejected")

SKILL_BANK = (
    "python", "sql", "machine learning", "deep learning", "tensorflow",
    "pytorch", "scikit-learn", "opencv", "mediapipe", "streamlit",
    "nlp", "pandas", "numpy", "docker", "fastapi", "git", "aws",
)

DEFAULT_JD = (
    "We are hiring an AI Engineer intern skilled in Python, Machine Learning, "
    "Scikit-learn, TensorFlow, NLP, OpenCV, Streamlit, SQL, and Pandas to build "
    "document mining pipelines, predictive models, and real-time dashboards."
)


# ---------------------------------------------------------------------------
# Custom Decorators
# ---------------------------------------------------------------------------
def timed_step(label):
    """Measure execution time of key pipeline functions."""
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if "timings" in st.session_state:
                st.session_state["timings"][label] = round(elapsed_ms, 2)
            return out
        return wrapper
    return decorator


def validate_stage(fn):
    """Ensure candidate lifecycle transitions stay within allowed ATS stages."""
    @wraps(fn)
    def wrapper(df, idx, new_stage, *args, **kwargs):
        if new_stage not in STAGES:
            raise ValueError(f"Unsupported stage: {new_stage}")
        return fn(df, idx, new_stage, *args, **kwargs)
    return wrapper


# ---------------------------------------------------------------------------
# Generators for Lazy Document Mining & Deadline Tracking
# ---------------------------------------------------------------------------
def stream_uploaded_resumes(files):
    """Lazily yield (name, extracted_text) from uploaded PDF/TXT resumes."""
    for f in files:
        raw = f.read()
        if f.name.lower().endswith(".pdf"):
            if not HAS_PYPDF:
                continue
            reader = PdfReader(io.BytesIO(raw))
            text = " ".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = raw.decode("utf-8", errors="ignore")
        cleaned = " ".join(text.split())
        if cleaned:
            yield f.name.rsplit(".", 1)[0], cleaned


def iter_deadline_alerts(df, within_days=3):
    """Yield urgent or overdue candidate follow-up records without copying the DataFrame."""
    today = date.today()
    for row in df.itertuples(index=False):
        if row.Stage in ("Selected", "Rejected"):
            continue
        days_left = (row.Deadline - today).days
        if days_left <= within_days:
            status = "Overdue" if days_left < 0 else ("Due Today" if days_left == 0 else f"Due in {days_left}d")
            yield {
                "Candidate": row.Name,
                "Stage": row.Stage,
                "Deadline": str(row.Deadline),
                "Alert": status,
                "Match %": row.Match,
            }


# ---------------------------------------------------------------------------
# Sample Data, AI Similarity & Lifecycle Helpers
# ---------------------------------------------------------------------------
def seed_candidates():
    today = date.today()
    return pd.DataFrame([
        {
            "Name": "Aarav Sharma",
            "Role": "AI Intern",
            "Stage": "Interview",
            "Deadline": today + timedelta(days=1),
            "Resume": "Python developer experienced in Scikit-learn, TensorFlow, Pandas, SQL, and Streamlit dashboards for phishing detection.",
        },
        {
            "Name": "Diya Nair",
            "Role": "ML Engineer",
            "Stage": "Applied",
            "Deadline": today + timedelta(days=3),
            "Resume": "Built OpenCV and MediaPipe pose tracking apps in Python with NumPy, Matplotlib, and FastAPI deployment.",
        },
        {
            "Name": "Rohan Verma",
            "Role": "AI Intern",
            "Stage": "Applied",
            "Deadline": today - timedelta(days=1),
            "Resume": "Computer science graduate focusing on NLP document mining, Scikit-learn, Hugging Face datasets, and Git.",
        },
        {
            "Name": "Meera Iyer",
            "Role": "Data Analyst",
            "Stage": "Selected",
            "Deadline": today + timedelta(days=5),
            "Resume": "Data analyst skilled in SQL, Excel, Tableau, and basic Python reporting scripts.",
        },
        {
            "Name": "Karthik Raj",
            "Role": "Backend Intern",
            "Stage": "Rejected",
            "Deadline": today - timedelta(days=4),
            "Resume": "Java Spring Boot and MySQL developer with REST API experience and Docker basics.",
        },
    ])


def extract_skills(text):
    low = text.lower()
    return [s for s in SKILL_BANK if s in low]


@timed_step("AI Similarity Scoring")
def score_candidates(df, jd_text):
    if df.empty or not jd_text.strip():
        return df

    corpus = [jd_text] + df["Resume"].tolist()
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf = vec.fit_transform(corpus)
    sims = cosine_similarity(tfidf[0:1], tfidf[1:]).ravel()

    jd_skills = set(extract_skills(jd_text))
    recs, matched_list, missing_list = [], [], []

    for score, res_text in zip(sims, df["Resume"]):
        pct = round(float(score) * 100.0, 1)
        cand_skills = set(extract_skills(res_text))
        matched = sorted(jd_skills & cand_skills)
        missing = sorted(jd_skills - cand_skills)

        if pct >= 35 or len(matched) >= 4:
            recs.append("Strong Fit")
        elif pct >= 18 or len(matched) >= 2:
            recs.append("Consider")
        else:
            recs.append("Low Fit")

        matched_list.append(", ".join(matched) if matched else "-")
        missing_list.append(", ".join(missing[:4]) if missing else "None")

    out = df.copy()
    out["Match"] = np.round(sims * 100.0, 1)
    out["Recommendation"] = recs
    out["Matched Skills"] = matched_list
    out["Missing Skills"] = missing_list
    return out


@validate_stage
def update_candidate_stage(df, idx, new_stage):
    df.at[idx, "Stage"] = new_stage
    return df


# ---------------------------------------------------------------------------
# Streamlit Dashboard
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI Applicant Tracking System", layout="wide")
st.title("AI-Powered Applicant Tracking System")
st.caption("Resume Document Mining + TF-IDF Cosine Similarity + Lifecycle & Deadline Tracking")

if "candidates" not in st.session_state:
    st.session_state["candidates"] = seed_candidates()
if "timings" not in st.session_state:
    st.session_state["timings"] = {}

with st.sidebar:
    st.header("Target Job & Filters")
    jd_text = st.text_area("Target Job Description", value=DEFAULT_JD, height=150)
    stage_filter = st.multiselect("Filter by Lifecycle Stage", STAGES, default=list(STAGES))
    min_match = st.slider("Minimum AI Match (%)", 0, 80, 0, 5)
    search_q = st.text_input("Search Name or Skill", "")
    alert_window = st.slider("Deadline Alert Window (days)", 1, 14, 3)

    st.divider()
    st.subheader("Upload Resumes (PDF / TXT)")
    uploaded_files = st.file_uploader(
        "Add candidate resumes", type=["pdf", "txt"], accept_multiple_files=True
    )
    if uploaded_files and st.button("Ingest Uploaded Resumes"):
        new_rows = []
        for name, text in stream_uploaded_resumes(uploaded_files):
            new_rows.append({
                "Name": name,
                "Role": "Applicant",
                "Stage": "Applied",
                "Deadline": date.today() + timedelta(days=3),
                "Resume": text,
            })
        if new_rows:
            st.session_state["candidates"] = pd.concat(
                [st.session_state["candidates"], pd.DataFrame(new_rows)], ignore_index=True
            )
            st.success(f"Added {len(new_rows)} candidate(s) via generator stream.")

scored_df = score_candidates(st.session_state["candidates"], jd_text)
st.session_state["candidates"] = scored_df

# Apply dashboard filters
mask = scored_df["Stage"].isin(stage_filter) & (scored_df["Match"] >= min_match)
if search_q.strip():
    q = search_q.strip().lower()
    mask &= (
        scored_df["Name"].str.lower().str.contains(q)
        | scored_df["Resume"].str.lower().str.contains(q)
    )
view_df = scored_df[mask].sort_values(by="Match", ascending=False)

# Top KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Applicants", len(scored_df))
k2.metric("In Interview", int((scored_df["Stage"] == "Interview").sum()))
k3.metric("Selected", int((scored_df["Stage"] == "Selected").sum()))
k4.metric("Strong Fit Recs", int((scored_df["Recommendation"] == "Strong Fit").sum()))
k5.metric("Scoring Latency", f"{st.session_state['timings'].get('AI Similarity Scoring', 0)} ms")

tab_board, tab_manage, tab_deadlines, tab_analytics = st.tabs(
    ["Candidate Rankings", "Add / Update Lifecycle", "Deadline Alerts", "Pipeline Analytics"]
)

with tab_board:
    display_cols = ["Name", "Role", "Stage", "Match", "Recommendation", "Deadline", "Matched Skills", "Missing Skills"]
    st.dataframe(view_df[display_cols], use_container_width=True, hide_index=True)

    csv_bytes = view_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button("Export Filtered Shortlist (CSV)", csv_bytes, "ats_shortlist.csv", "text/csv")

with tab_manage:
    col_u, col_a = st.columns(2)

    with col_u:
        st.subheader("Update Candidate Lifecycle")
        names = scored_df["Name"].tolist()
        if names:
            pick_name = st.selectbox("Select Candidate", names)
            pick_idx = scored_df.index[scored_df["Name"] == pick_name][0]
            curr_stage = scored_df.at[pick_idx, "Stage"]
            new_stage = st.selectbox("New Lifecycle Stage", STAGES, index=STAGES.index(curr_stage))
            new_deadline = st.date_input("Follow-up Deadline", value=scored_df.at[pick_idx, "Deadline"])
            if st.button("Save Lifecycle Update"):
                updated = update_candidate_stage(st.session_state["candidates"], pick_idx, new_stage)
                updated.at[pick_idx, "Deadline"] = new_deadline
                st.session_state["candidates"] = updated
                st.rerun()

    with col_a:
        st.subheader("Add New Applicant")
        with st.form("add_applicant", clear_on_submit=True):
            a_name = st.text_input("Full Name")
            a_role = st.text_input("Target Role", "AI Intern")
            a_stage = st.selectbox("Initial Stage", STAGES)
            a_deadline = st.date_input("Review Deadline", value=date.today() + timedelta(days=3))
            a_resume = st.text_area("Resume Summary / Skills", height=100)
            if st.form_submit_button("Add Applicant") and a_name.strip() and a_resume.strip():
                new_entry = pd.DataFrame([{
                    "Name": a_name.strip(),
                    "Role": a_role.strip(),
                    "Stage": a_stage,
                    "Deadline": a_deadline,
                    "Resume": a_resume.strip(),
                }])
                st.session_state["candidates"] = pd.concat(
                    [st.session_state["candidates"], new_entry], ignore_index=True
                )
                st.rerun()

with tab_deadlines:
    st.subheader(f"Automated Deadline Tracker (Next {alert_window} Days & Overdue)")
    alerts = list(iter_deadline_alerts(scored_df, within_days=alert_window))
    if alerts:
        st.dataframe(pd.DataFrame(alerts), use_container_width=True, hide_index=True)
    else:
        st.info("No urgent or overdue candidate deadlines in this window.")

with tab_analytics:
    c_left, c_right = st.columns(2)

    with c_left:
        stage_counts = scored_df["Stage"].value_counts().reindex(STAGES, fill_value=0)
        fig1, ax1 = plt.subplots(figsize=(5, 3.2))
        ax1.bar(stage_counts.index, stage_counts.values, color=["#2563eb", "#f59e0b", "#16a34a", "#dc2626"])
        ax1.set_title("Applicants by Lifecycle Stage")
        ax1.set_ylabel("Count")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)
        fig1.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with c_right:
        ranked = scored_df.sort_values("Match", ascending=True)
        fig2, ax2 = plt.subplots(figsize=(5, 3.2))
        ax2.barh(ranked["Name"], ranked["Match"], color="#0ea5e9")
        ax2.set_xlim(0, 100)
        ax2.set_xlabel("AI Match Score (%)")
        ax2.set_title("Candidate Resume-to-JD Similarity")
        ax2.grid(axis="x", linestyle="--", alpha=0.4)
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)