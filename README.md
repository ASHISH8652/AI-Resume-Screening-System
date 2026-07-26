<div align="center">

# 📄 AI Resume Screening System

### AI-powered resume screening with ATS match analysis, career recommendations, and an AI resume coach

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-47%20passing-brightgreen)](tests/)

**[Live Demo](#-deploy-on-streamlit-cloud) · [Features](#-features) · [Quick Start](#-quick-start) · [Architecture](#-how-it-works)**

</div>

---

Upload a resume (PDF) and a job description, and this app predicts the resume's
job category, scores it against the job description, flags missing skills, and
generates a full career recommendation report — all through a live Streamlit
dashboard.

Built as an AI/ML internship project.

**Author:** Ashish Kumar Prusty

---

## ✨ Features

| | |
|---|---|
| 🎯 **Resume Classification** | Predicts job category across **25 categories** (Data Science, Java Developer, DevOps Engineer, HR, Civil Engineer, and more) using TF-IDF + Logistic Regression, with a confidence score |
| 📊 **ATS Scoring** | A weighted score from four components: skill match, keyword similarity (cosine similarity in TF-IDF space), resume section completeness, and resume length |
| 🔍 **Skill Gap Analysis** | Detects skills present in the resume and compares them against both the job description and the predicted career path |
| 🤖 **AI Resume Coach** | Prioritized, actionable recommendations (🔴 High / 🟡 Medium / 🟢 Low) based on what's actually missing |
| 🚀 **Career Recommendation Engine** | Recommended roles, certifications, hiring companies, salary range, learning platforms, and a roadmap — for all 25 categories |
| 📄 **PDF + JSON Export** | A professional PDF report and a JSON export of recommendations, generated in-memory |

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

```bash
# 1. Clone the repo
git clone https://github.com/ASHISH8652/AI-Resume-Screening-System.git
cd AI-Resume-Screening-System

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the model (writes classifier.pkl and tfidf.pkl)
python train_model.py

# 5. Run the app
streamlit run app.py
```

The first run automatically downloads a few small NLTK corpora (stopwords,
wordnet) if they aren't already cached — no manual setup needed.

Once the app is running, click **"🎯 Try Sample Data"** to see a full analysis
immediately, without needing your own resume file.

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub (already done ✅).
2. Go to **[share.streamlit.io](https://share.streamlit.io)** → **New app**.
3. Select this repository and branch, set **Main file path** to `app.py`.
4. Click **Deploy**.

That's it — `requirements.txt` is auto-detected, NLTK data downloads itself on
first run, and if the shipped `classifier.pkl` ever mismatches the scikit-learn
version Streamlit Cloud installs, the app shows a **"🔧 Train Model Now"**
button that fixes it in one click (see [Troubleshooting](#-troubleshooting)).

---

## 📂 Project Structure

This project is intentionally **flat** — every file lives directly at the
repository root, with no `src/`, `data/`, or `models/` subfolders.

> **Why flat?** GitHub's web "Add files via upload" interface doesn't preserve
> folder nesting when you drag in individual files — it silently flattens
> everything. Rather than fight that, the project is *designed* to be flat, so
> uploading files one at a time can never break an import path again.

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
on 100% of the data afterward, since the dataset is small enough that every
example is worth keeping. This dataset has very distinctive per-category
vocabulary (e.g. "SAP ABAP" only appears in SAP Developer resumes), which is
why accuracy is this high.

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
expected a `src/` package. The current version is fully flat (no `src/`
anywhere) — make sure every `.py` file listed in [Project Structure](#-project-structure)
is uploaded directly to the repo root, not inside a subfolder.

**`AttributeError: 'LogisticRegression' object has no attribute 'multi_class'`**
(or similar errors from inside scikit-learn) — `classifier.pkl` was trained
with a different scikit-learn version than the one installed here. Pickled
scikit-learn models aren't reliably portable across versions. The app detects
this automatically on startup and shows a **"🔧 Train Model Now"** button that
retrains using whatever scikit-learn is installed — just click it. (Or
manually: delete `classifier.pkl` and `tfidf.pkl`, then run `python train_model.py`.)

**NLTK `LookupError` on a fresh install** — shouldn't happen; `preprocessing.py`
auto-downloads the corpora it needs on first import. If it does, run:
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## 🗺️ Roadmap (Post-Internship)

- [ ] Multi-resume ranking — upload several resumes against one JD, rank them
- [ ] LLM-based resume rewrite suggestions
- [ ] Interview question generator based on the resume + predicted role
- [ ] Recruiter-facing analytics dashboard across many candidates

---

## ⚙️ Tech Stack

Python • Streamlit • scikit-learn (TF-IDF + Logistic Regression) • NLTK •
pdfplumber • Plotly • ReportLab

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

<div align="center">

Built with ❤️ by **Ashish Kumar Prusty**

</div>
