"""
=============================================================
AI Resume Screening System with ATS Match Analysis
=============================================================

AI-powered resume analysis: ATS scoring, job-category
classification, skill-gap detection, and career recommendations.

Author  : Ashish Kumar Prusty
=============================================================
"""

from __future__ import annotations

import re
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from ai_resume_coach import (
    display_priorities,
    display_recommendations,
    export_recommendation_data,
    generate_resume_recommendations,
    overall_summary,
    prioritize_recommendations,
    recruiter_feedback,
)
from ats_engine import (
    keyword_similarity,
    overall_ats_score,
    resume_length_score,
    resume_quality,
    skill_match,
)
from charts import (
    analytics_dashboard,
    ats_breakdown,
    category_confidence_chart,
    score_interpretation,
)
from classifier import (
    load_artifacts,
    predict_category_with_confidence,
    predict_top_categories,
)
from config import (
    JOB_DESCRIPTIONS_CSV_PATH,
    SAMPLE_JD_PATH,
    SAMPLE_RESUME_PATH,
    STYLE_CSS_PATH,
    ensure_directories,
)
from dashboard import (
    about_project,
    footer,
    hero_section,
    progress_score,
    render_detected_skills,
    render_missing_skills,
    resume_information,
    resume_sections,
    score_dashboard,
    score_legend,
    section_title,
    show_ats_card,
    show_prediction,
    sidebar_summary,
)
from pdf_parser import extract_text_from_pdf
from preprocessing import preprocess_text
from recommendation import (
    display_career_report,
    display_learning_priority,
    generate_career_engine,
)
from report_generator import generate_pdf_report
from skill_extractor import extract_skills, load_skills

import pandas as pd

# ============================================================
# PAGE CONFIGURATION — must be the first Streamlit call
# ============================================================

st.set_page_config(
    page_title="AI Resume Screening System",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()

# ============================================================
# LOAD CSS
# ============================================================

if STYLE_CSS_PATH.exists():
    st.markdown(f"<style>{STYLE_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ============================================================
# CACHED RESOURCES
# ============================================================

@st.cache_resource(show_spinner=False)
def get_model_and_vectorizer():
    return load_artifacts()


@st.cache_data(show_spinner=False)
def get_skills_database() -> list[str]:
    return load_skills()


@st.cache_data(show_spinner=False)
def get_job_descriptions() -> pd.DataFrame:
    if JOB_DESCRIPTIONS_CSV_PATH.exists():
        return pd.read_csv(JOB_DESCRIPTIONS_CSV_PATH)
    return pd.DataFrame(columns=["Category", "Job Title", "Required Skills", "Job Description"])


def _model_is_usable(model, vectorizer) -> bool:
    """
    A quick smoke test, run once at startup: try predict_proba on a
    trivial input. Catches a real failure mode — the shipped .pkl
    files were trained with a different scikit-learn version than
    the one installed here, and pickled models aren't reliably
    portable across versions — before the user ever uploads a resume.
    """

    try:
        vector = vectorizer.transform(["test"])
        model.predict(vector)
        model.predict_proba(vector)
        return True
    except Exception:
        return False


def _train_model_now() -> None:
    """Train fresh, right here, using whatever scikit-learn is installed locally."""

    from classifier import load_dataset, save_artifacts, train_and_evaluate
    from config import RAW_DATA_PATH

    with st.spinner("Training the classifier with your local scikit-learn — this takes under a minute..."):
        df = load_dataset(RAW_DATA_PATH)
        results = train_and_evaluate(df)
        save_artifacts(results["model"], results["vectorizer"])

    st.cache_resource.clear()
    st.success(f"Model trained (held-out accuracy: {results['accuracy']}%). Reloading...")
    st.rerun()


model_ready = False

try:
    classifier_model, tfidf_vectorizer = get_model_and_vectorizer()
    model_ready = _model_is_usable(classifier_model, tfidf_vectorizer)
except Exception:
    model_ready = False

if not model_ready:
    st.warning(
        "**No usable trained model found.** This happens either on first run, or when "
        "`classifier.pkl` was trained with a different scikit-learn version than "
        "the one installed here — pickled scikit-learn models aren't reliably portable "
        "across machines/versions."
    )
    if st.button("🔧 Train Model Now", type="primary"):
        _train_model_now()
    st.stop()

skills_database = get_skills_database()
job_descriptions_df = get_job_descriptions()

if not skills_database:
    st.warning("⚠️ Skills database (skills.csv) is empty or missing — skill detection will be limited.")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("🧠 AI Resume Analyzer")
    st.caption("Resume Intelligence Platform")
    st.divider()

    st.markdown("### ✨ Features")
    st.markdown(
        "✅ Resume Classification\n\n"
        "✅ ATS Score Prediction\n\n"
        "✅ Skill Gap Analysis\n\n"
        "✅ AI Resume Coach\n\n"
        "✅ Career Recommendations\n\n"
        "✅ PDF Report Export"
    )
    st.divider()

    st.markdown("### ⚙️ Model Stack")
    st.info("TF-IDF + Logistic Regression\n\nCosine Similarity\n\nNLTK NLP Pipeline")
    st.divider()

    if st.session_state.get("analysis"):
        result = st.session_state["analysis"]
        sidebar_summary(
            result["ats_score"],
            result["predicted_category"],
            len(result["detected_skills"]),
        )

    st.caption("Developed by Ashish Kumar Prusty")


# ============================================================
# HERO
# ============================================================

hero_section()
st.write("")


# ============================================================
# HELPERS (small, presentation-only — no separate module needed)
# ============================================================

def _estimate_experience_years(text: str) -> int:
    matches = re.findall(r"(\d+)\+?\s*(?:years?|yrs?)\b", text.lower())
    return max((int(m) for m in matches), default=0)


def _build_section_checklist(found_sections: list[str]) -> dict[str, bool]:
    found_lower = {s.lower() for s in found_sections}
    checklist = {
        "Education": "education" in found_lower,
        "Experience": "experience" in found_lower,
        "Projects": ("project" in found_lower) or ("projects" in found_lower),
        "Skills": "skills" in found_lower,
        "Certifications": ("certification" in found_lower) or ("certifications" in found_lower),
        "Internship": "internship" in found_lower,
    }
    return checklist


def _run_analysis(resume_text: str, jd_text: str, resume_filename: str) -> dict:
    """The full pipeline. Returns everything the dashboard needs."""

    cleaned_resume = preprocess_text(resume_text)
    cleaned_jd = preprocess_text(jd_text)

    # Skill extraction runs on RAW text — preprocessing strips the
    # punctuation that skills like "C++" or "Node.js" depend on.
    detected_skills = extract_skills(resume_text, skills_database)
    required_skills = extract_skills(jd_text, skills_database)

    predicted_category, confidence = predict_category_with_confidence(
        cleaned_resume, classifier_model, tfidf_vectorizer
    )
    top_categories = predict_top_categories(cleaned_resume, classifier_model, tfidf_vectorizer, top_n=5)

    skill_score = skill_match(detected_skills, required_skills)
    keyword_score = keyword_similarity(cleaned_resume, cleaned_jd, tfidf_vectorizer)
    quality_score, found_sections = resume_quality(resume_text)
    length_score = resume_length_score(len(resume_text))
    ats_score = overall_ats_score(skill_score, keyword_score, quality_score, length_score)

    career = generate_career_engine(predicted_category, detected_skills)
    career_missing_skills = career["Report"]["Missing Skills"]

    resume_lower = resume_text.lower()

    recommendations = generate_resume_recommendations(
        missing_skills=career_missing_skills,
        resume_length=len(resume_text),
        quality_score=quality_score,
        keyword_score=keyword_score,
        project_count=resume_lower.count("project"),
        experience_years=_estimate_experience_years(resume_text),
        has_education="education" in resume_lower,
        certification_count=resume_lower.count("certificat"),
        achievement_count=resume_lower.count("achievement"),
        has_linkedin="linkedin" in resume_lower,
        has_github="github" in resume_lower,
        has_portfolio="portfolio" in resume_lower,
    )
    priority = prioritize_recommendations(recommendations)
    summary_text = overall_summary(ats_score)
    feedback_text = recruiter_feedback(ats_score)

    return {
        "resume_filename": resume_filename,
        "resume_text": resume_text,
        "cleaned_resume": cleaned_resume,
        "predicted_category": predicted_category,
        "confidence": confidence,
        "top_categories": top_categories,
        "detected_skills": detected_skills,
        "required_skills": required_skills,
        "skill_score": skill_score,
        "keyword_score": keyword_score,
        "quality_score": quality_score,
        "found_sections": found_sections,
        "length_score": length_score,
        "ats_score": ats_score,
        "career": career,
        "career_missing_skills": career_missing_skills,
        "recommendations": recommendations,
        "priority": priority,
        "summary_text": summary_text,
        "feedback_text": feedback_text,
        "generated_on": datetime.now().strftime("%d %B %Y %I:%M %p"),
    }


# ============================================================
# UPLOAD SECTION
# ============================================================

section_title("📤 Upload Documents")

col1, col2 = st.columns(2)

with col1:
    uploaded_resume = st.file_uploader("Resume (PDF)", type=["pdf"])

with col2:
    jd_mode = st.radio(
        "Job description source",
        ["Paste text", "Upload .txt", "Use a sample JD"],
        horizontal=True,
    )

    jd_text_input = ""

    if jd_mode == "Paste text":
        jd_text_input = st.text_area("Paste the job description", height=160, placeholder="Paste the job description here...")
    elif jd_mode == "Upload .txt":
        uploaded_jd_file = st.file_uploader("Job description (.txt)", type=["txt"])
        if uploaded_jd_file is not None:
            jd_text_input = uploaded_jd_file.read().decode("utf-8", errors="ignore")
    else:
        if not job_descriptions_df.empty:
            chosen_role = st.selectbox("Choose a role", job_descriptions_df["Category"].tolist())
            row = job_descriptions_df.loc[job_descriptions_df["Category"] == chosen_role].iloc[0]
            jd_text_input = (
                f"{row['Job Title']}\n\n{row['Job Description']}\n\n"
                f"Required Skills: {row['Required Skills']}"
            )
            with st.expander("Preview sample job description"):
                st.write(jd_text_input)
        else:
            st.warning("No sample job descriptions available.")

st.write("")
left, right = st.columns([3, 1])
with left:
    analyze_clicked = st.button("🚀 Analyze Resume", width="stretch", type="primary")
with right:
    sample_clicked = st.button("🎯 Try Sample Data", width="stretch")


# ============================================================
# RUN ANALYSIS
# ============================================================

if sample_clicked:
    if SAMPLE_RESUME_PATH.exists() and SAMPLE_JD_PATH.exists():
        with st.spinner("Analyzing sample resume..."):
            sample_resume_text = extract_text_from_pdf(SAMPLE_RESUME_PATH)
            sample_jd_text = SAMPLE_JD_PATH.read_text(encoding="utf-8")
            try:
                st.session_state["analysis"] = _run_analysis(
                    sample_resume_text, sample_jd_text, "sample_resume.pdf"
                )
            except RuntimeError as error:
                st.error(str(error))
    else:
        st.error("Sample data files are missing from the project root.")

elif analyze_clicked:
    if uploaded_resume is None:
        st.warning("Please upload a resume PDF.")
    elif not jd_text_input.strip():
        st.warning("Please provide a job description (paste, upload, or pick a sample).")
    else:
        with st.spinner("Reading resume..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_resume.getvalue())
                pdf_path = tmp.name
            try:
                resume_text = extract_text_from_pdf(pdf_path)
            finally:
                Path(pdf_path).unlink(missing_ok=True)

        if not resume_text.strip():
            st.error(
                "Couldn't extract any text from this PDF. It may be a scanned "
                "image without a text layer — try a PDF exported directly from "
                "Word/Google Docs instead."
            )
        else:
            with st.spinner("Running the analysis pipeline..."):
                try:
                    st.session_state["analysis"] = _run_analysis(
                        resume_text, jd_text_input, uploaded_resume.name
                    )
                except RuntimeError as error:
                    st.error(str(error))


# ============================================================
# DASHBOARD — reads from session_state so it survives reruns
# (e.g. a download button click) instead of disappearing.
# ============================================================

if st.session_state.get("analysis"):
    r = st.session_state["analysis"]

    st.divider()
    section_title("📊 Resume Analysis Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        show_ats_card(r["ats_score"])
    with col2:
        show_prediction(r["predicted_category"], r["confidence"])

    score_dashboard(r["skill_score"], r["keyword_score"], r["quality_score"], r["length_score"])

    resume_information(r["resume_filename"], r["predicted_category"], len(r["resume_text"]))

    st.divider()
    section_title("📈 ATS Score Progress")
    progress_score("Skill Match", r["skill_score"])
    progress_score("Keyword Similarity", r["keyword_score"])
    progress_score("Resume Quality", r["quality_score"])
    progress_score("Resume Length", r["length_score"])

    st.divider()
    render_detected_skills(r["detected_skills"])
    st.write("")
    render_missing_skills(r["career_missing_skills"])

    st.divider()
    resume_sections(_build_section_checklist(r["found_sections"]))

    st.divider()
    section_title("📊 Analytics")
    analytics_dashboard(
        r["skill_score"], r["keyword_score"], r["quality_score"], r["length_score"],
        r["detected_skills"], r["career_missing_skills"],
    )

    categories = [c for c, _ in r["top_categories"]]
    probabilities = [p for _, p in r["top_categories"]]
    category_confidence_chart(categories, probabilities)

    ats_breakdown(r["skill_score"], r["keyword_score"], r["quality_score"], r["length_score"])
    score_interpretation(r["ats_score"])

    st.divider()
    section_title("🤖 AI Resume Coach")
    display_recommendations(r["recommendations"])
    display_priorities(r["priority"])

    st.divider()
    section_title("🧠 AI Summary")
    st.info(r["summary_text"])
    st.write("**Recruiter's view:**")
    st.success(r["feedback_text"])

    st.divider()
    section_title("🚀 Career Recommendation Engine")
    display_career_report(r["career"]["Report"])
    display_learning_priority(r["career"]["Learning Priority"])

    level, message = r["career"]["Career Readiness"]
    st.subheader("🎯 Career Readiness")
    ({"Excellent": st.success, "Very Good": st.success, "Good": st.warning,
      "Average": st.warning, "Beginner": st.error}.get(level, st.info))(f"**{level}** — {message}")

    st.subheader("📈 Future Growth Roadmap")
    for item in r["career"]["Future Growth"]:
        st.markdown(f"✅ {item}")

    # --------------------------------------------------------
    # REPORT EXPORT
    # --------------------------------------------------------

    st.divider()
    section_title("📄 Export Report")

    report_data = {
        "Candidate Name": r["resume_filename"],
        "Predicted Category": r["predicted_category"],
        "ATS Score": r["ats_score"],
        "Skill Match": r["skill_score"],
        "Keyword Match": r["keyword_score"],
        "Resume Quality": r["quality_score"],
        "Resume Length": r["length_score"],
        "Detected Skills": r["detected_skills"],
        "Missing Skills": r["career_missing_skills"],
        "Recommendations": r["recommendations"],
        "Summary": r["summary_text"],
        "Recruiter Feedback": r["feedback_text"],
        "Generated On": r["generated_on"],
    }

    with st.expander("📋 Preview report data"):
        st.json(report_data)

    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
        try:
            pdf_bytes = generate_pdf_report(report_data)
            st.download_button(
                "📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"{Path(r['resume_filename']).stem}_ATS_Report.pdf",
                mime="application/pdf",
                width="stretch",
            )
        except Exception as error:
            st.warning(f"PDF generation failed: {error}")

    with dl_col2:
        json_data = export_recommendation_data(r["recommendations"], r["ats_score"])
        st.download_button(
            "💾 Download Recommendations (JSON)",
            data=json_data,
            file_name="ai_recommendations.json",
            mime="application/json",
            width="stretch",
        )

    st.divider()
    score_legend()
    about_project()

else:
    st.info("👆 Upload a resume and provide a job description, then click **Analyze Resume** — or try the sample data.")


footer()
