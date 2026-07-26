"""
=========================================================
AI Resume Coach
AI Resume Screening System
=========================================================

Turns the raw analysis signals (missing skills, scores,
resume signals like whether a GitHub link is present) into
plain-English, actionable recommendations, prioritized by
how much they'd likely move the needle.

This module did not exist in any uploaded file — it was
imported everywhere but never written. Built fresh here to
match the call signature every app.py draft already used.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import json

import streamlit as st


def generate_resume_recommendations(
    missing_skills: list[str],
    resume_length: int,
    quality_score: float,
    keyword_score: float,
    project_count: int = 0,
    experience_years: int = 0,
    has_education: bool = True,
    certification_count: int = 0,
    achievement_count: int = 0,
    has_linkedin: bool = False,
    has_github: bool = False,
    has_portfolio: bool = False,
) -> list[str]:
    """
    Build a list of specific, actionable recommendations from the
    analysis signals. Order matters — highest-impact items first,
    since `prioritize_recommendations` uses position as a tiebreaker.
    """

    recommendations: list[str] = []

    # --- Skills (highest impact on ATS match) ---
    if missing_skills:
        top_missing = ", ".join(missing_skills[:5])
        recommendations.append(
            f"Add or highlight these in-demand skills if you have them: {top_missing}."
        )

    # --- Keyword alignment with the job description ---
    if keyword_score < 50:
        recommendations.append(
            "Your resume's wording doesn't closely match the job description's language — "
            "mirror a few of its exact phrases (e.g. tool and framework names) where genuinely true."
        )

    # --- Resume completeness / sections ---
    if quality_score < 70:
        recommendations.append(
            "Add clearer section headers (Education, Experience, Projects, Skills, Certifications) "
            "so both ATS parsers and recruiters can scan your resume quickly."
        )

    # --- Length ---
    if resume_length < 1500:
        recommendations.append(
            "Your resume looks quite short — expand on your projects and responsibilities with "
            "specific details, technologies used, and outcomes."
        )
    elif resume_length > 6000:
        recommendations.append(
            "Your resume is fairly long — trim less relevant content so the strongest points "
            "aren't buried."
        )

    # --- Projects ---
    if project_count == 0:
        recommendations.append(
            "Add a Projects section — even 2-3 academic or personal projects with a one-line "
            "outcome each make a strong impression."
        )

    # --- Experience ---
    if experience_years == 0:
        recommendations.append(
            "If you don't have formal work experience yet, list internships, academic projects, "
            "or freelance work under an Experience section — recruiters expect to see it there."
        )

    # --- Education ---
    if not has_education:
        recommendations.append("Add an Education section with your degree, institution, and year.")

    # --- Certifications ---
    if certification_count == 0:
        recommendations.append(
            "Consider adding a relevant certification — it's a quick, credible signal of skill depth."
        )

    # --- Achievements / quantified results ---
    if achievement_count == 0:
        recommendations.append(
            "Quantify at least one achievement with a number (e.g. \"improved accuracy by 12%\", "
            "\"reduced processing time by 30%\") — measurable impact stands out far more than a "
            "plain task description."
        )

    # --- Links ---
    if not has_github:
        recommendations.append("Add a GitHub link so recruiters can see your actual code.")
    if not has_linkedin:
        recommendations.append("Add your LinkedIn profile link near the top of your resume.")
    if not has_portfolio:
        recommendations.append("If you have one, add a portfolio link showcasing your best work.")

    if not recommendations:
        recommendations.append(
            "Strong resume overall — no major gaps detected. Focus on tailoring it per application."
        )

    return recommendations


def prioritize_recommendations(recommendations: list[str]) -> dict[str, list[str]]:
    """
    Sort recommendations into High / Medium / Low priority based on
    keywords that indicate how foundational the gap is.
    """

    high_signals = ("skill", "keyword", "section", "quantify", "achievement")
    medium_signals = ("project", "experience", "certification", "short", "long")

    priority: dict[str, list[str]] = {"High": [], "Medium": [], "Low": []}

    for recommendation in recommendations:
        lowered = recommendation.lower()

        if any(signal in lowered for signal in high_signals):
            priority["High"].append(recommendation)
        elif any(signal in lowered for signal in medium_signals):
            priority["Medium"].append(recommendation)
        else:
            priority["Low"].append(recommendation)

    return priority


def overall_summary(ats_score: float) -> str:
    """One-paragraph plain-English summary of where the resume stands."""

    if ats_score >= 90:
        return (
            "This resume is in excellent shape — strong skill coverage, good keyword "
            "alignment with the job description, and well-organized sections. It should "
            "pass most ATS filters comfortably."
        )
    if ats_score >= 80:
        return (
            "This is a strong resume with only minor gaps. A few targeted tweaks to skills "
            "or keyword alignment would push it into the top tier."
        )
    if ats_score >= 70:
        return (
            "This resume is solid but has room to improve — most likely in skill coverage "
            "or keyword alignment with the specific job description."
        )
    if ats_score >= 60:
        return (
            "This resume needs meaningful work before applying — several important skills "
            "or sections appear to be missing relative to the target role."
        )
    return (
        "This resume is unlikely to pass ATS screening in its current form. Focus first on "
        "adding the missing core skills and completing standard resume sections."
    )


def recruiter_feedback(ats_score: float) -> str:
    """A short note in the voice of a recruiter skimming the resume."""

    if ats_score >= 90:
        return "As a recruiter, I'd shortlist this candidate for an interview without hesitation."
    if ats_score >= 80:
        return "As a recruiter, I'd shortlist this candidate, with a couple of clarifying questions."
    if ats_score >= 70:
        return "As a recruiter, I'd consider this candidate but would want to see stronger skill alignment."
    if ats_score >= 60:
        return "As a recruiter, I'd likely pass on this resume in its current form — key skills seem to be missing."
    return "As a recruiter, this resume would probably not make it past an initial screen right now."


def export_recommendation_data(recommendations: list[str], ats_score: float) -> str:
    """
    JSON string of the full coaching output, ready for
    st.download_button's `data=` argument (which needs str/bytes,
    not a dict).
    """

    priority = prioritize_recommendations(recommendations)

    payload = {
        "ats_score": ats_score,
        "summary": overall_summary(ats_score),
        "recruiter_feedback": recruiter_feedback(ats_score),
        "recommendations": recommendations,
        "priority": priority,
    }

    return json.dumps(payload, indent=2, ensure_ascii=False)


# =========================================================
# STREAMLIT DISPLAY
# =========================================================

def display_recommendations(recommendations: list[str]) -> None:
    st.subheader("🤖 AI Resume Coach")

    if not recommendations:
        st.success("No recommendations — this resume looks complete.")
        return

    for recommendation in recommendations:
        st.info(f"💡 {recommendation}")


def display_priorities(priority: dict[str, list[str]]) -> None:
    st.subheader("📊 Recommendation Priority")

    cols = st.columns(3)
    labels = {"High": "🔴 High", "Medium": "🟡 Medium", "Low": "🟢 Low"}

    for col, level in zip(cols, ("High", "Medium", "Low")):
        with col:
            st.metric(labels[level], len(priority[level]))
