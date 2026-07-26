"""
=========================================================
Professional PDF Report Generator
AI Resume Screening System
=========================================================

Fix note: earlier drafts had generate_pdf_report() write to a
file path and return that path (a string). Every app.py draft
called it with a single `report_data` dict and expected bytes
back for st.download_button — so the download button was
receiving a file path string instead of PDF bytes. This version
takes the dict and returns bytes directly, no disk write.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_STYLES = getSampleStyleSheet()
_TITLE_STYLE = _STYLES["Heading1"]
_TITLE_STYLE.alignment = TA_CENTER
_HEADING_STYLE = _STYLES["Heading2"]
_NORMAL_STYLE = _STYLES["BodyText"]


def _header() -> list:
    return [
        Paragraph("AI Resume Screening Report", _TITLE_STYLE),
        Spacer(1, 0.25 * inch),
        Paragraph(
            f"Generated on: {datetime.now().strftime('%d %B %Y %I:%M %p')}",
            _NORMAL_STYLE,
        ),
        Spacer(1, 0.25 * inch),
    ]


def _candidate_table(candidate_name: str, predicted_category: str) -> Table:
    data = [["Candidate", candidate_name], ["Predicted Role", predicted_category]]

    table = Table(data, colWidths=[170, 300])
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#4F46E5")),
            ("TEXTCOLOR", (0, 0), (0, -1), colors.white),
            ("GRID", (0, 0), (-1, -1), 1, colors.grey),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("BACKGROUND", (1, 0), (1, -1), colors.whitesmoke),
        ])
    )
    return table


def _score_table(ats: float, skill: float, keyword: float, quality: float, length: float) -> Table:
    data = [
        ["Metric", "Score"],
        ["Overall ATS Score", f"{ats:.2f}%"],
        ["Skill Match", f"{skill:.2f}%"],
        ["Keyword Match", f"{keyword:.2f}%"],
        ["Resume Quality", f"{quality:.2f}%"],
        ["Resume Length", f"{length:.2f}%"],
    ]

    table = Table(data, colWidths=[260, 170])
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    return table


def _list_section(title: str, items: list[str], empty_message: str) -> list:
    elements = [Paragraph(title, _HEADING_STYLE)]

    if items:
        elements.append(Paragraph(", ".join(sorted(items)), _NORMAL_STYLE))
    else:
        elements.append(Paragraph(empty_message, _NORMAL_STYLE))

    elements.append(Spacer(1, 0.2 * inch))
    return elements


def _recommendations_section(recommendations: list) -> list:
    elements = [Paragraph("AI Resume Improvement Suggestions", _HEADING_STYLE)]

    if not recommendations:
        elements.append(Paragraph("No recommendations available.", _NORMAL_STYLE))
    else:
        for rec in recommendations:
            text = rec["text"] if isinstance(rec, dict) else str(rec)
            elements.append(Paragraph(f"• {text}", _NORMAL_STYLE))

    elements.append(Spacer(1, 0.2 * inch))
    return elements


def _text_section(title: str, text: str) -> list:
    return [
        Paragraph(title, _HEADING_STYLE),
        Paragraph(text, _NORMAL_STYLE),
        Spacer(1, 0.25 * inch),
    ]


def _performance_section(score: float) -> list:
    if score >= 90:
        performance = "Excellent"
    elif score >= 80:
        performance = "Very Good"
    elif score >= 70:
        performance = "Good"
    elif score >= 60:
        performance = "Average"
    else:
        performance = "Needs Improvement"

    table = Table([["Overall Performance", performance]], colWidths=[220, 220])
    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.green),
            ("TEXTCOLOR", (0, 0), (0, 0), colors.white),
            ("BACKGROUND", (1, 0), (1, 0), colors.whitesmoke),
            ("GRID", (0, 0), (-1, -1), 1, colors.black),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    return [table, Spacer(1, 0.3 * inch)]


def generate_pdf_report(report_data: dict) -> bytes:
    """
    Build the PDF report from the report_data dict app.py already
    assembles, and return raw PDF bytes (ready for
    st.download_button's `data=` argument — no temp file involved).

    Expected keys (all optional except reasonable defaults apply):
        Candidate Name, Predicted Category / Resume Category,
        ATS Score, Skill Match, Keyword Match, Resume Quality,
        Resume Length, Detected Skills, Missing Skills,
        Recommendations, Summary / AI Summary,
        Recruiter Feedback
    """

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer)

    elements: list = []
    elements.extend(_header())

    candidate_name = report_data.get("Candidate Name", "Candidate")
    category = report_data.get("Predicted Category") or report_data.get("Resume Category", "N/A")

    elements.append(_candidate_table(candidate_name, category))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("ATS Score Report", _HEADING_STYLE))
    elements.append(
        _score_table(
            report_data.get("ATS Score", 0),
            report_data.get("Skill Match", 0),
            report_data.get("Keyword Match", 0),
            report_data.get("Resume Quality", 0),
            report_data.get("Resume Length", 0),
        )
    )
    elements.append(Spacer(1, 0.35 * inch))

    elements.extend(_performance_section(report_data.get("ATS Score", 0)))

    elements.extend(_list_section(
        "Detected Skills", report_data.get("Detected Skills", []), "No skills detected.",
    ))
    elements.extend(_list_section(
        "Missing Skills", report_data.get("Missing Skills", []), "Excellent! No missing skills detected.",
    ))

    summary = report_data.get("Summary") or report_data.get("AI Summary", "")
    if summary:
        elements.extend(_text_section("Resume Summary", summary))

    feedback = report_data.get("Recruiter Feedback", "")
    if feedback:
        elements.extend(_text_section("Recruiter Feedback", feedback))

    elements.extend(_recommendations_section(report_data.get("Recommendations", [])))

    elements.append(Spacer(1, 0.5 * inch))
    elements.append(Paragraph("<b>Generated by AI Resume Screening System</b>", _NORMAL_STYLE))
    elements.append(Paragraph("Powered by NLP • Machine Learning • ATS Engine", _NORMAL_STYLE))

    doc.build(elements)

    return buffer.getvalue()
