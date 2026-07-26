"""
=========================================================
Unit Tests — Skill Extractor
AI Resume Screening System
=========================================================

Author : Ashish Kumar Prusty
=========================================================
"""

from skill_extractor import extract_skills, load_skills


def test_load_skills_returns_nonempty_list():
    skills = load_skills()
    assert isinstance(skills, list)
    assert len(skills) > 0
    assert all(skill == skill.lower() for skill in skills)


def test_load_skills_missing_file_returns_empty_list():
    skills = load_skills("this/path/does/not/exist.csv")
    assert skills == []


def test_extract_skills_basic_match():
    skills_db = ["python", "java", "sql"]
    text = "Experienced in Python and SQL development."

    detected = extract_skills(text, skills_db)

    assert "python" in detected
    assert "sql" in detected
    assert "java" not in detected


def test_extract_skills_handles_punctuated_skill_names():
    """C++ and Node.js must not become false substring matches or misses."""

    skills_db = ["c++", "c", "node.js"]
    text = "Built backend services with Node.js and some legacy C++ code."

    detected = extract_skills(text, skills_db)

    assert "c++" in detected
    assert "node.js" in detected


def test_extract_skills_no_false_positive_on_substring():
    """'java' should not match inside 'javascript'."""

    skills_db = ["java"]
    text = "Frontend built with JavaScript."

    detected = extract_skills(text, skills_db)

    assert "java" not in detected


def test_extract_skills_empty_text():
    assert extract_skills("", ["python"]) == []


def test_extract_skills_empty_database():
    assert extract_skills("python developer", []) == []
