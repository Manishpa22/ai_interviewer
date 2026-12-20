"""Small helpers shared by the app."""

import os

import streamlit as st
from dotenv import load_dotenv
from docx import Document
from pypdf import PdfReader

load_dotenv()


def get_key(name):
    # Find a key in .env or in Streamlit deployment secrets.
    value = os.getenv(name)
    if value:
        return value
    try:
        value = st.secrets[name]
    except Exception:
        value = None
    if not value:
        raise Exception(
            f"A required API key is missing. Open your .env file, add {name}, and restart the app."
        )
    return value


def read_resume(uploaded_file):
    # Read PDF and DOCX resumes safely and return a useful amount of text.
    name = getattr(uploaded_file, "name", "")
    lower_name = name.lower()
    if not lower_name.endswith((".pdf", ".docx")):
        raise Exception(
            "That file format is not supported. Please upload your resume as a .pdf or .docx file."
        )
    try:
        uploaded_file.seek(0)
        if lower_name.endswith(".pdf"):
            reader = PdfReader(uploaded_file)
            if reader.is_encrypted:
                raise Exception("encrypted")
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n\n".join(pages).strip()
        else:
            document = Document(uploaded_file)
            parts = [paragraph.text.strip() for paragraph in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text.strip() for cell in row.cells))
            text = "\n".join(part for part in parts if part).strip()
    except Exception:
        raise Exception(
            "I couldn't open this resume. It may be damaged or password-protected. "
            "Please try another PDF or DOCX file."
        )
    if len(text) < 100:
        raise Exception(
            "I couldn't find enough readable text in this resume. "
            "Please upload a PDF or DOCX where you can select and copy the text."
        )
    return text[:6000]


def clean_one_line(text, max_length):
    # Remove line breaks and repeated spaces before untrusted text enters instructions.
    cleaned = " ".join(str(text).split())
    return cleaned[:max_length]
