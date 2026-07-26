<div align="center">

# 📄 AI Resume Screening System

<h3>Upload a resume. Get an ATS score, a career path, and a coach — instantly.</h3>

<p>An AI-powered resume screening tool that classifies a resume's job category,<br/>scores it against a job description, flags missing skills, and generates a full<br/>career recommendation report — all through a live Streamlit dashboard.</p>

<br/>

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-resume-screening-system-s6njh5atpsl8vttspbq2w4.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-47%20passing-brightgreen)](tests/)

<br/>

**[🚀 Live Demo](https://ai-resume-screening-system-s6njh5atpsl8vttspbq2w4.streamlit.app/)** &nbsp;·&nbsp; **[Quick Start](#-quick-start)** &nbsp;·&nbsp; **[Features](#-features)** &nbsp;·&nbsp; **[How It Works](#️-how-it-works)**

</div>

---

## What is this?

| | |
|---|---|
| **Classify** | Predicts the resume's job category across **25 categories**, with a confidence score |
| **Score** | An ATS match score against a job description, broken into four weighted components |
| **Coach** | Flags missing skills and gives prioritized, actionable recommendations |
| **Guide** | A full career path report — roles, certifications, hiring companies, salary range, and a learning roadmap |

No account needed. Runs entirely on a rule-based + classical ML pipeline — no external API keys required.

---

## Preview

<!-- Add a screenshot of the live dashboard here -->
<!-- ![AI Resume Screening System Preview](preview.png) -->

**[→ Try it live](https://ai-resume-screening-system-s6njh5atpsl8vttspbq2w4.streamlit.app/)** — click **"🎯 Try Sample Data"** on the app for an instant demo, no upload needed.

---

## ✨ Features

| Feature | Detail |
|---|---|
| 🎯 **Resume Classification** | 25 job categories (Data Science, Java Developer, DevOps Engineer, HR, Civil Engineer, and more) via TF-IDF + Logistic Regression |
| 📊 **ATS Scoring** | Weighted score: skill match, keyword similarity (TF-IDF cosine similarity), resume section completeness, resume length |
| 🔍 **Skill Gap Analysis** | Detects skills in the resume and compares them against both the job description and the predicted career path |
| 🤖 **AI Resume Coach** | Prioritized recommendations — 🔴 High / 🟡 Medium / 🟢 Low — based on what's actually missing |
| 🚀 **Career Recommendation Engine** | Recommended roles, certifications, hiring companies, salary range, learning platforms, and a roadmap — for all 25 categories |
| 📄 **PDF + JSON Export** | A professional PDF report and a JSON export of recommendations, generated in-memory |
| 🔧 **Self-Healing Model Check** | Detects a scikit-learn version mismatch on startup and offers a one-click retrain — no command line needed |

---

## 🖼️ How It Works

```
   Resume (PDF)          Job Description
        │                       │
        ▼                       ▼
   Text Extraction        Text Extraction
        │                       │
        └───────────┬───────────┘
                     ▼
            NLP Preprocessing
       (clean → stopwords → lemmatize)
                     │
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   Skill Match   TF-IDF Cosine   Resume
   (vs. JD)      Similarity      Quality
        │            │            │
        └────────────┼────────────┘
                     ▼
             Overall ATS Score
                     │
        ┌────────────┼────────────┐
        ▼                         ▼
  Job Category              Career Engine
  Classification          (roles, certs,
  (TF-IDF + LogReg)      salary, roadmap)
        │                         │
        └────────────┬────────────┘
                     ▼
          AI Resume Coach +
       PDF / JSON Report Export
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### 1 — Clone

```bash
git clone https://github.com/ASHISH8652/AI-Resume-Screening-System.git
cd AI-Resume-Screening-System
```

### 2 — Install & train

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
python train_model.py         # writes classifier.pkl and tfidf.pkl
```

### 3 — Run

```bash
streamlit run app.py
```

NLTK corpora (stopwords, wordnet) download automatically on first run — no
manual setup needed. Click **"🎯 Try Sample Data"** in the app for an instant
end-to-end demo.

---

## ☁️ Live Demo & Deployment

**[ai-resume-screening-system-s6njh5atpsl8vttspbq2w4.streamlit.app](https://ai-resume-screening-system-s6njh5atpsl8vttspbq2w4.streamlit.app/)**

> **Note:** Streamlit Community Cloud's free tier puts apps to sleep after a
> period of inactivity. If you see a "Zzz — this app has gone to sleep"
> screen, just click **"Yes, get this app back up!"** — it wakes up in
> under a minute.

Deployed on **Streamlit Community Cloud**. To deploy your own fork:

1. Push this repo to GitHub.
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → **New app**.
3. Select the repo/branch, set **Main file path** to `app.py`.
4. Click **Deploy**.

`requirements.txt` is auto-detected, and NLTK data downloads itself on first
run. If the shipped `classifier.pkl` ever mismatches the scikit-learn version
Streamlit Cloud installs, the app shows a **"🔧 Train Model Now"** button that
fixes it in one click — see [Troubleshooting](#️-troubleshooting).

---

## 📂 Project Structure

This project is intentionally **flat** — every file lives directly at the
repository root, with no `src/`, `data/`, or `models/` subfolders, since
GitHub's web upload interface doesn't preserve folder nesting.

```
AI-Resume-Screening-System/
├── app.py                        # Streamlit app — the only UI entry point
├── train_model.py                # Run this to (re)train the classifier
├── config.py                     # Every file path, defined once
│
├── preprocessing.py               # Text cleaning / NLP pipeline
├── pdf_parser.py                  # PDF → text
├── skill_extractor.py             # Load skills.csv, detect skills in text
├── classifier.py                  # Train + predict job category
├── ats_engine.py                  # The four ATS component scores
├── recommendation.py              # Career recommendation engine (25 categories)
├── ai_resume_coach.py             # Prioritized improvement recommendations
├── dashboard.py                   # Streamlit UI components
├── charts.py                      # Plotly charts
├── report_generator.py            # PDF report generation
│
├── UpdatedResumeDataSet.csv        # Training data (962 resumes, 25 categories)
├── skills.csv                      # ~180 skills the app can detect
├── job_descriptions.csv            # Sample JD per category
│
├── classifier.pkl                  # Trained LogisticRegression
├── tfidf.pkl                       # Fitted TfidfVectorizer
├── training_metrics.json           # Held-out accuracy from the last training run
│
├── sample_resume.pdf                # Used by "Try Sample Data" and by tests
├── sample_job_description.txt
├── style.css                        # The dark glassmorphism theme
│
├── requirements.txt
├── conftest.py                      # Lets pytest find root-level modules from tests/
└── tests/                           # pytest — 47 tests
```

---

## 🧠 Model Performance

Trained on `UpdatedResumeDataSet.csv` — 962 resumes across 25 job categories.

| Metric | Score |
|---|---|
| Held-out accuracy | **99.48%** |
| Held-out macro F1 | **99.45%** |
| Categories | 25 |
| Training samples | 962 |

Reported on a stratified 80/20 split; the model that actually ships is refit
on 100% of the data afterward. This dataset has very distinctive per-category
vocabulary (e.g. "SAP ABAP" only appears in SAP Developer resumes), which is
part of why accuracy is this high.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

47 tests across preprocessing, PDF parsing, skill extraction, ATS scoring, and
the classifier.

---

## 🛠️ Troubleshooting

**`ModuleNotFoundError: No module named 'src'`** — an old version of `app.py`
expected a `src/` package. The current version is fully flat — make sure every
`.py` file in [Project Structure](#-project-structure) is uploaded directly to
the repo root, not inside a subfolder.

**`AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`**
(or similar errors from inside scikit-learn) — `classifier.pkl` was trained
with a different scikit-learn version than the one installed here. Pickled
scikit-learn models aren't reliably portable across versions. The app detects
this on startup and shows a **"🔧 Train Model Now"** button — just click it.
(Or manually: delete `classifier.pkl` and `tfidf.pkl`, then run
`python train_model.py`.)

**NLTK `LookupError` on a fresh install** — shouldn't happen; `preprocessing.py`
auto-downloads what it needs on first import. If it does anyway:
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## 🗺️ Roadmap

- [x] Resume classification across 25 categories (TF-IDF + Logistic Regression)
- [x] ATS scoring — skill match, keyword similarity, quality, length
- [x] Skill gap analysis vs. job description and vs. career path
- [x] AI Resume Coach with prioritized recommendations
- [x] Career recommendation engine for all 25 categories
- [x] PDF + JSON report export, generated in-memory
- [x] Sample data demo mode
- [x] Self-healing model check + one-click retrain
- [x] 47 automated tests
- [x] Deployed on Streamlit Community Cloud
- [ ] Multi-resume ranking — upload several resumes against one JD, rank them
- [ ] LLM-based resume rewrite suggestions
- [ ] Interview question generator based on the resume + predicted role
- [ ] Recruiter-facing analytics dashboard across many candidates

---

## ⚙️ Tech Stack

| Layer | Technology |
|---|---|
| App | Streamlit |
| ML | scikit-learn (TF-IDF + Logistic Regression) |
| NLP | NLTK |
| PDF parsing | pdfplumber |
| PDF report generation | ReportLab |
| Charts | Plotly |
| Testing | Pytest |
| Deployment | Streamlit Community Cloud |

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

<div align="center">

<br/>

**[⭐ Star this repo](https://github.com/ASHISH8652/AI-Resume-Screening-System)** &nbsp;·&nbsp;
**[🚀 Live Demo](https://ai-resume-screening-system-s6njh5atpsl8vttspbq2w4.streamlit.app/)** &nbsp;·&nbsp;
**[🐛 Report a bug](https://github.com/ASHISH8652/AI-Resume-Screening-System/issues)**

<br/>

Built with ❤️ by **Ashish Kumar Prusty**

</div>
