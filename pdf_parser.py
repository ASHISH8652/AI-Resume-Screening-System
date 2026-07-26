"""
=========================================================
PDF Parser
AI Resume Screening System
=========================================================

Extracts raw text from a PDF resume.

Author : Ashish Kumar Prusty
=========================================================
"""

from __future__ import annotations

import os
from pathlib import Path

import pdfplumber


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """
    Extract text from a PDF resume.

    Parameters
    ----------
    pdf_path : str | Path
        Path to a PDF file on disk.

    Returns
    -------
    str
        The concatenated text of every page. Empty string if the
        PDF has no extractable text (e.g. a scanned image with no
        OCR layer) rather than raising an error, since that is a
        normal-enough case the caller should handle gracefully.
    """

    pdf_path = str(pdf_path)

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}. Please provide a valid resume PDF path."
        )

    text_parts: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    return "\n".join(text_parts)
