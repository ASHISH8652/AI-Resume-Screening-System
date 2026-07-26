"""
=========================================================
Skill Extraction Module
AI Resume Screening System
=========================================================

Loads the skills database and detects which of those skills
appear in a piece of text (a resume or a job description).

This module deliberately does ONE thing — detect skills in
text. "Missing skills relative to a job" lives in ats_engine
(vs. a job description) and recommendation (vs. a career
path), so the same concept isn't defined three different
ways in three different files.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from config import SKILLS_CSV_PATH


def load_skills(csv_path: str | Path | None = None) -> list[str]:
    """
    Load the skills database.

    Parameters
    ----------
    csv_path : str | Path | None
        Optional override. If omitted, uses the project's
        canonical data/skills/skills.csv (see src/config.py).

    Returns
    -------
    list[str]
        Lowercase, deduplicated, sorted list of known skills.
        Returns an empty list (never raises) if the file is
        missing or malformed, so the app can still run and
        show a clear "no skills loaded" state instead of crashing.
    """

    path = Path(csv_path) if csv_path is not None else SKILLS_CSV_PATH

    if not path.exists():
        return []

    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return []

    if "Skill" not in df.columns:
        return []

    skills = (
        df["Skill"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.lower()
    )

    skills = skills[skills != ""].unique().tolist()

    return sorted(skills)


def extract_skills(text: str, skills_database: list[str]) -> list[str]:
    """
    Return the skills from `skills_database` that appear as whole
    words/phrases in `text`.

    Parameters
    ----------
    text : str
        Text to search. Works on raw or preprocessed text; skill
        names with punctuation (e.g. "C++", "Node.js") are matched
        against the raw text since preprocessing strips punctuation.
    skills_database : list[str]
        Skills to look for (as returned by `load_skills`).

    Returns
    -------
    list[str]
        Sorted, deduplicated list of detected skills (lowercase).
    """

    if not text or not skills_database:
        return []

    text_lower = text.lower()

    detected = []

    for skill in skills_database:
        # \b word-boundary matching would fail on skills containing
        # non-word characters like "C++" or "Node.js", so escape the
        # skill but only require boundaries where the skill itself
        # starts/ends with a word character.
        pattern = re.escape(skill)

        if skill[:1].isalnum():
            pattern = r"\b" + pattern
        if skill[-1:].isalnum():
            pattern = pattern + r"\b"

        if re.search(pattern, text_lower):
            detected.append(skill)

    return sorted(set(detected))
