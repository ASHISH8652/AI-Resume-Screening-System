"""
=========================================================
Dashboard Components
AI Resume Screening System
=========================================================

Reusable Streamlit UI components for the results dashboard.

Naming note: earlier drafts had a function called
`detected_skills()` here AND a variable called
`detected_skills` in app.py holding the actual skill list —
same for `missing_skills`. Whichever was imported last quietly
shadowed the other. Every render function here is prefixed
`render_` so that can't happen again.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import streamlit as st


# =========================================================
# HERO SECTION
# =========================================================

def hero_section() -> None:
    st.markdown(
        """
<div class="hero fade-up">
<h1 class="gradient-text">📄 AI Resume Screening System</h1>
<p>
Analyze resumes using Artificial Intelligence, Natural Language
Processing, Machine Learning, and ATS Scoring.
</p>
</div>
""",
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    st.markdown(f"## {title}")


def subtitle(text: str) -> None:
    st.caption(text)


# =========================================================
# COLOR / STATUS HELPERS
# =========================================================

def score_color(score: float) -> str:
    if score >= 85:
        return "#16A34A"
    if score >= 70:
        return "#F59E0B"
    return "#DC2626"


def score_status(score: float) -> str:
    if score >= 90:
        return "Excellent"
    if score >= 80:
        return "Very Good"
    if score >= 70:
        return "Good"
    if score >= 60:
        return "Average"
    return "Needs Improvement"


# =========================================================
# SCORE CARDS
# =========================================================

def show_ats_card(score: float) -> None:
    color = score_color(score)
    status = score_status(score)

    st.markdown(
        f"""
<div class="metric-card">
<h3>🎯 Overall ATS Score</h3>
<h1 style="color:{color};">{score:.2f}%</h1>
<b>{status}</b>
</div>
""",
        unsafe_allow_html=True,
    )


def show_prediction(category: str, confidence: float | None = None) -> None:
    confidence_html = f"<p>Confidence: {confidence:.1f}%</p>" if confidence is not None else ""

    st.markdown(
        f"""
<div class="metric-card">
<h3>💼 Predicted Job Category</h3>
<h2>{category}</h2>
{confidence_html}
</div>
""",
        unsafe_allow_html=True,
    )


def metric_card(title: str, value: float, emoji: str = "📊") -> None:
    color = score_color(value)

    st.markdown(
        f"""
<div class="metric-card">
<h3>{emoji} {title}</h3>
<h2 style="color:{color};">{value:.2f}%</h2>
</div>
""",
        unsafe_allow_html=True,
    )


def score_dashboard(
    skill_score: float,
    keyword_score: float,
    quality_score: float,
    length_score: float,
) -> None:
    c1, c2 = st.columns(2)

    with c1:
        metric_card("Skill Match", skill_score, "🛠️")
        metric_card("Resume Quality", quality_score, "📄")

    with c2:
        metric_card("Keyword Match", keyword_score, "🔍")
        metric_card("Resume Length", length_score, "📏")


def progress_score(title: str, score: float) -> None:
    st.write(f"**{title}**")
    st.progress(min(max(score / 100, 0.0), 1.0))
    st.caption(f"{score:.2f}%")


# =========================================================
# RESUME INFO
# =========================================================

def resume_information(filename: str, category: str, resume_length: int) -> None:
    st.subheader("📄 Resume Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(f"**File Name**\n\n{filename}")
    with col2:
        st.success(f"**Predicted Category**\n\n{category}")
    with col3:
        st.warning(f"**Characters**\n\n{resume_length}")


def render_detected_skills(skills: list[str]) -> None:
    st.subheader("🛠 Detected Skills")

    if not skills:
        st.warning("No skills detected.")
        return

    pills = "".join(f'<span class="badge-success">{skill.title()}</span> ' for skill in skills)
    st.markdown(f'<div style="line-height:2.6;">{pills}</div>', unsafe_allow_html=True)


def render_missing_skills(missing: list[str]) -> None:
    st.subheader("❌ Missing Skills")

    if not missing:
        st.success("Excellent! No missing skills detected.")
        return

    pills = "".join(f'<span class="badge-danger">{skill.title()}</span> ' for skill in missing)
    st.markdown(f'<div style="line-height:2.6;">{pills}</div>', unsafe_allow_html=True)


def resume_sections(sections: dict[str, bool]) -> None:
    st.subheader("📑 Resume Sections")

    for section, present in sections.items():
        if present:
            st.success(f"✅ {section}")
        else:
            st.error(f"❌ {section}")


# =========================================================
# SIDEBAR SUMMARY
# =========================================================

def sidebar_summary(ats_score: float, category: str, total_skills: int) -> None:
    with st.sidebar:
        st.markdown("---")
        st.subheader("📊 Summary")
        st.metric("ATS Score", f"{ats_score:.2f}%")
        st.metric("Skills Detected", total_skills)
        st.write("**Category**")
        st.write(category)
        st.markdown("---")


# =========================================================
# LEGEND / ABOUT / FOOTER
# =========================================================

def score_legend() -> None:
    with st.expander("📖 ATS Score Legend"):
        st.markdown(
            """
🟢 **90–100** → Excellent
🟡 **75–89** → Very Good
🟠 **60–74** → Average
🔴 **Below 60** → Needs Improvement
"""
        )


def about_project() -> None:
    with st.expander("ℹ️ About This Project"):
        st.write(
            """
This AI Resume Screening System uses:

- Natural Language Processing
- Machine Learning (TF-IDF + Logistic Regression)
- Cosine Similarity for keyword matching
- Rule-based ATS scoring
- A career recommendation engine

Built as an AI/ML internship project.
"""
        )


def footer() -> None:
    st.markdown("---")
    st.markdown(
        """
<div class="footer">
<h4>📄 AI Resume Screening System</h4>
<p>Built with ❤️ using Python • Streamlit • Scikit-learn • NLP</p>
</div>
""",
        unsafe_allow_html=True,
    )
