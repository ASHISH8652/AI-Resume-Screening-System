"""
=========================================================
Charts Module
AI Resume Screening System
=========================================================

This module contains all visualization functions
used in the AI Resume Screening System.

Author : Ashish Kumar Prusty
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import streamlit as st


# =========================================================
# COMMON LAYOUT
# =========================================================

def apply_layout(fig: go.Figure) -> go.Figure:
    """
    Apply the app's dark theme to every chart — transparent
    background so it sits naturally on the dark page, light text,
    and subtle gridlines. Matches the CSS variables in
    assets/style.css (--dark, --text-light, --primary, --border).
    """

    fig.update_layout(
        template="plotly_dark",
        font=dict(
            family="Poppins, Segoe UI, sans-serif",
            size=14,
            color="#D1D5DB",
        ),
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=420,
        hovermode="closest",
        showlegend=True,
        title_font=dict(color="#FFFFFF", size=17),
        legend=dict(font=dict(color="#D1D5DB")),
    )

    fig.update_xaxes(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.08)", zerolinecolor="rgba(255,255,255,.12)")

    return fig


# =========================================================
# DISPLAY CHART
# =========================================================

def show_chart(fig: go.Figure) -> None:
    """
    Display Plotly figure inside Streamlit.
    """

    st.plotly_chart(
        fig,
        width="stretch",
    )


# =========================================================
# BAR CHART
# =========================================================

def score_bar_chart(
    skill_score: float,
    keyword_score: float,
    quality_score: float,
    length_score: float,
):
    """
    Display ATS score comparison.
    """

    df = pd.DataFrame({

        "Metric":[
            "Skill Match",
            "Keyword Match",
            "Resume Quality",
            "Resume Length",
        ],

        "Score":[
            skill_score,
            keyword_score,
            quality_score,
            length_score,
        ]

    })

    fig = px.bar(

        df,

        x="Metric",

        y="Score",

        text="Score",

        title="ATS Component Scores",

        color="Metric",

        color_discrete_map={
            "Skill Match": "#2563EB",
            "Keyword Match": "#06B6D4",
            "Resume Quality": "#22C55E",
            "Resume Length": "#F59E0B",
        },

    )

    fig.update_traces(

        texttemplate="%{text:.1f}%",

        textposition="outside"

    )

    fig.update_yaxes(range=[0,100])

    apply_layout(fig)

    show_chart(fig)


# =========================================================
# PIE CHART
# =========================================================

def skill_distribution_chart(
    detected_skills: list,
    missing_skills: list,
):
    """
    Pie chart for skill distribution.
    """

    values = [

        len(detected_skills),

        len(missing_skills)

    ]

    labels = [

        "Matched Skills",

        "Missing Skills"

    ]

    fig = go.Figure(

        data=[

            go.Pie(

                labels=labels,

                values=values,

                hole=0.55,

                textinfo="percent+label",

                marker=dict(
                    colors=["#22C55E", "#EF4444"],
                    line=dict(color="#08111F", width=2),
                ),

            )

        ]

    )

    fig.update_layout(

        title="Skill Distribution"

    )

    apply_layout(fig)

    show_chart(fig)

# =========================================================
# ATS GAUGE CHART
# =========================================================

def ats_gauge(score: float):
    """
    Display ATS Gauge Chart.
    """

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",

            value=score,

            number={
                "suffix": "%",
                "font": {"color": "#FFFFFF"},
            },

            title={
                "text": "Overall ATS Score",
                "font": {"color": "#D1D5DB"},
            },

            gauge={

                "axis": {
                    "range": [0, 100],
                    "tickcolor": "#D1D5DB",
                    "tickfont": {"color": "#D1D5DB"},
                },

                "bar": {
                    "color": "#2563EB"
                },

                "bgcolor": "rgba(255,255,255,.03)",

                "borderwidth": 1,

                "bordercolor": "rgba(255,255,255,.08)",

                "steps": [

                    {
                        "range": [0, 40],
                        "color": "rgba(239, 68, 68, .18)"
                    },

                    {
                        "range": [40, 70],
                        "color": "rgba(245, 158, 11, .18)"
                    },

                    {
                        "range": [70, 90],
                        "color": "rgba(37, 99, 235, .18)"
                    },

                    {
                        "range": [90, 100],
                        "color": "rgba(34, 197, 94, .18)"
                    }

                ]
            }
        )
    )

    apply_layout(fig)

    show_chart(fig)


# =========================================================
# RADAR CHART
# =========================================================

def radar_chart(
    skill_score,
    keyword_score,
    quality_score,
    length_score,
):
    """
    ATS Radar Chart.
    """

    categories = [

        "Skill",

        "Keyword",

        "Quality",

        "Length"

    ]

    values = [

        skill_score,

        keyword_score,

        quality_score,

        length_score

    ]

    fig = go.Figure()

    fig.add_trace(

        go.Scatterpolar(

            r=values,

            theta=categories,

            fill="toself",

            name="ATS",

            line=dict(color="#06B6D4"),

            fillcolor="rgba(6, 182, 212, .25)",

        )

    )

    fig.update_layout(

        polar=dict(

            bgcolor="rgba(255,255,255,.02)",

            radialaxis=dict(

                visible=True,

                range=[0, 100],

                gridcolor="rgba(255,255,255,.1)",

            ),

            angularaxis=dict(
                gridcolor="rgba(255,255,255,.1)",
            ),

        ),

        title="ATS Performance Radar"

    )

    apply_layout(fig)

    show_chart(fig)


# =========================================================
# HORIZONTAL SKILL CHART
# =========================================================

def skill_bar_chart(
    skills: list
):
    """
    Display detected skills.
    """

    if len(skills) == 0:

        st.warning("No detected skills.")

        return

    df = pd.DataFrame({

        "Skill": skills,

        "Value": [1] * len(skills)

    })

    fig = px.bar(

        df,

        x="Value",

        y="Skill",

        orientation="h",

        title="Detected Skills",

        color_discrete_sequence=["#22C55E"],

    )

    fig.update_layout(

        showlegend=False

    )

    apply_layout(fig)

    show_chart(fig)


# =========================================================
# RESUME SECTION CHART
# =========================================================

def section_completion_chart(
    sections: dict
):
    """
    Resume section completion.
    """

    labels = list(sections.keys())

    values = [

        1 if value else 0

        for value in sections.values()

    ]

    fig = px.bar(

        x=labels,

        y=values,

        title="Resume Sections"

    )

    fig.update_yaxes(

        tickvals=[0, 1],

        ticktext=["Missing", "Present"]

    )

    apply_layout(fig)

    show_chart(fig)


# =========================================================
# PERFORMANCE LEVEL
# =========================================================

def performance_level(score):
    """
    ATS Performance Badge.
    """

    if score >= 90:

        st.success("🏆 Excellent Resume")

    elif score >= 80:

        st.success("⭐ Very Good Resume")

    elif score >= 70:

        st.warning("🟡 Good Resume")

    elif score >= 60:

        st.warning("🟠 Average Resume")

    else:

        st.error("🔴 Needs Improvement")


# =========================================================
# CHART DIVIDER
# =========================================================

def chart_divider():
    """
    Visual divider.
    """

    st.markdown("---")

# =========================================================
# CATEGORY CONFIDENCE CHART
# =========================================================

def category_confidence_chart(categories: list, probabilities: list):
    """
    Display prediction confidence for job categories.
    """

    df = pd.DataFrame({
        "Category": categories,
        "Confidence": probabilities
    })

    fig = px.bar(
        df,
        x="Confidence",
        y="Category",
        orientation="h",
        title="Prediction Confidence",
        text="Confidence",
        color_discrete_sequence=["#2563EB"],
    )

    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig.update_xaxes(range=[0, 100])

    apply_layout(fig)
    fig.update_layout(showlegend=False)

    show_chart(fig)


# =========================================================
# RESUME STATISTICS
# =========================================================

def resume_statistics(
    resume_length: int,
    total_words: int,
    unique_words: int,
    total_skills: int
):
    """
    Display resume statistics.
    """

    st.subheader("📊 Resume Statistics")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Characters", resume_length)

    with c2:
        st.metric("Words", total_words)

    with c3:
        st.metric("Unique Words", unique_words)

    with c4:
        st.metric("Detected Skills", total_skills)


# =========================================================
# AI RECOMMENDATION PRIORITY
# =========================================================

def recommendation_priority(priority_scores: dict):
    """
    Show AI recommendation priorities.
    """

    if not priority_scores:
        return

    df = pd.DataFrame({
        "Area": list(priority_scores.keys()),
        "Priority": list(priority_scores.values())
    })

    fig = px.bar(
        df,
        x="Area",
        y="Priority",
        title="AI Recommendation Priority",
        text="Priority",
        color="Area",
        color_discrete_map={"High": "#EF4444", "Medium": "#F59E0B", "Low": "#22C55E"},
    )

    fig.update_traces(
        texttemplate="%{text:.0f}",
        textposition="outside"
    )

    apply_layout(fig)
    fig.update_layout(showlegend=False)

    show_chart(fig)


# =========================================================
# ATS SCORE BREAKDOWN
# =========================================================

def ats_breakdown(
    skill_score,
    keyword_score,
    quality_score,
    length_score
):
    """
    Display ATS breakdown table.
    """

    st.subheader("📋 ATS Score Breakdown")

    df = pd.DataFrame({

        "Component":[
            "Skill Match",
            "Keyword Match",
            "Resume Quality",
            "Resume Length"
        ],

        "Score":[
            round(skill_score,2),
            round(keyword_score,2),
            round(quality_score,2),
            round(length_score,2)
        ]

    })

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )


# =========================================================
# SCORE INTERPRETATION
# =========================================================

def score_interpretation(score):
    """
    Explain ATS score.
    """

    st.subheader("🧠 ATS Interpretation")

    if score >= 90:

        st.success(
            "Excellent resume. Ready for most ATS systems."
        )

    elif score >= 80:

        st.info(
            "Very strong resume with minor improvements possible."
        )

    elif score >= 70:

        st.warning(
            "Good resume but additional optimization is recommended."
        )

    elif score >= 60:

        st.warning(
            "Resume requires significant improvement before applying."
        )

    else:

        st.error(
            "Resume is unlikely to pass ATS screening."
        )


# =========================================================
# DOWNLOAD PLACEHOLDER
# =========================================================

def export_section():
    """
    Future export section.
    """

    st.subheader("📥 Export")

    st.info(
        "PDF Report Export will be enabled in the next module."
    )


# =========================================================
# ANALYTICS DASHBOARD
# =========================================================

def analytics_dashboard(
    skill_score,
    keyword_score,
    quality_score,
    length_score,
    detected_skills,
    missing_skills
):
    """
    Complete analytics dashboard.
    """

    chart_divider()

    score_bar_chart(
        skill_score,
        keyword_score,
        quality_score,
        length_score
    )

    chart_divider()

    ats_gauge(
        (
            skill_score +
            keyword_score +
            quality_score +
            length_score
        ) / 4
    )

    chart_divider()

    radar_chart(
        skill_score,
        keyword_score,
        quality_score,
        length_score
    )

    chart_divider()

    skill_distribution_chart(
        detected_skills,
        missing_skills
    )

    chart_divider()

    performance_level(
        (
            skill_score +
            keyword_score +
            quality_score +
            length_score
        ) / 4
    )
