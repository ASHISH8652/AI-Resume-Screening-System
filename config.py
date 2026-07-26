"""
=========================================================
Project Configuration
AI Resume Screening System
=========================================================

Every path used anywhere in this project is defined here,
exactly once. No other module should hardcode a path.

Flat layout: this project has no `src/` package and no
`data/`/`models/` subfolders — every file lives directly at
the project root. This is deliberate: GitHub's web "Add files
via upload" interface silently drops folder nesting, and a
flat repo can't be flattened any further by that.

Author  : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------
# Root of the project — this file's own directory
# ----------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------
# Data
# ----------------------------------------------------------

RAW_DATA_PATH = PROJECT_ROOT / "UpdatedResumeDataSet.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "processed_resume_dataset.csv"

SKILLS_CSV_PATH = PROJECT_ROOT / "skills.csv"
JOB_DESCRIPTIONS_CSV_PATH = PROJECT_ROOT / "job_descriptions.csv"

# ----------------------------------------------------------
# Models
# ----------------------------------------------------------

CLASSIFIER_PATH = PROJECT_ROOT / "classifier.pkl"
VECTORIZER_PATH = PROJECT_ROOT / "tfidf.pkl"
METRICS_PATH = PROJECT_ROOT / "training_metrics.json"

# ----------------------------------------------------------
# Assets
# ----------------------------------------------------------

STYLE_CSS_PATH = PROJECT_ROOT / "style.css"

# ----------------------------------------------------------
# Sample data (used by the app's "Try Sample Data" button and by tests)
# ----------------------------------------------------------

SAMPLE_RESUME_PATH = PROJECT_ROOT / "sample_resume.pdf"
SAMPLE_JD_PATH = PROJECT_ROOT / "sample_job_description.txt"


def ensure_directories() -> None:
    """
    Kept for compatibility with code that calls it at startup.
    With a flat layout there are no subdirectories to create —
    everything lives at PROJECT_ROOT, which always exists.
    """

    return None
