"""
AI Candidate Screening Portal
------------------------------
Upload resumes (PDF/DOCX), paste a Job Title + JD, and get each candidate
auto-scored, star-rated, and exported to a clean Excel file.

Matching engine:
  1) Tries Groq API (LLM-based semantic scoring) if a valid API key is provided.
  2) Falls back automatically to local TF-IDF keyword matching if the Groq
     call fails for any reason (bad key, rate limit, network error, etc.)

Run:
    pip install -r requirements.txt
    streamlit run candidate_screening_app.py
"""

import io
import re
import json
import requests
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- Resume text extraction ----
import pdfplumber
import docx

st.set_page_config(page_title="AI Candidate Screening Portal", layout="wide")

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL_DEFAULT = "llama-3.3-70b-versatile"

EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(\+?\d{1,3}[\s-]?)?\(?\d{3,5}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}")


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------
def extract_text(uploaded_file):
    """Extract raw text from a PDF or DOCX uploaded file."""
    name = uploaded_file.name.lower()
    text = ""
    try:
        if name.endswith(".pdf"):
            with pdfplumber.open(uploaded_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        elif name.endswith(".docx"):
            document = docx.Document(uploaded_file)
            text = "\n".join(p.text for p in document.paragraphs)
        else:
            text = uploaded_file.read().decode("utf-8", errors="ignore")
    except Exception as e:
        text = ""
        st.warning(f"Could not fully parse {uploaded_file.name}: {e}")
    return text.strip()


def extract_contact_info(text):
    """Pull candidate name, email, phone out of resume text with simple heuristics."""
    email_match = EMAIL_RE.search(text)
    email = email_match.group(0) if email_match else "Not found"

    phone_match = PHONE_RE.search(text)
    phone = phone_match.group(0).strip() if phone_match else "Not found"

    # Name heuristic: first non-empty line that isn't an email/phone/URL and
    # is short enough to plausibly be a name.
    name = "Not found"
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if EMAIL_RE.search(line) or PHONE_RE.search(line) or "http" in line.lower():
            continue
        if 2 <= len(line.split()) <= 5 and len(line) < 60:
            name = line
            break

    return name, email, phone


# ---------------------------------------------------------------------------
# Scoring engines
# ---------------------------------------------------------------------------
def score_with_groq(api_key, model, jd_text, job_title, resume_text):
    """
    Calls Groq's OpenAI-compatible chat completions endpoint and asks the
    model to return a strict JSON match score. Raises on any failure so the
    caller can fall back to local scoring.
    """
    system_prompt = (
        "You are an expert technical recruiter. Compare the candidate resume "
        "against the job description and job title. Respond with STRICT JSON "
        'only, no prose, in the exact format: {"match_score": <integer 0-100>, '
        '"reason": "<one short sentence>"}'
    )
    user_prompt = (
        f"JOB TITLE: {job_title}\n\n"
        f"JOB DESCRIPTION:\n{jd_text}\n\n"
        f"CANDIDATE RESUME:\n{resume_text[:6000]}"
    )

    resp = requests.post(
        GROQ_ENDPOINT,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 150,
        },
        timeout=20,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]

    # Model may wrap JSON in backticks despite instructions; strip them.
    cleaned = content.strip().strip("`").replace("json\n", "").strip()
    parsed = json.loads(cleaned)
    score = int(parsed["match_score"])
    return max(0, min(100, score))


def score_with_tfidf(jd_text, resume_text):
    """Local fallback: TF-IDF cosine similarity between JD and resume, as a percentage."""
    if not resume_text.strip():
        return 0
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        matrix = vectorizer.fit_transform([jd_text, resume_text])
        sim = cosine_similarity(matrix[0:1], matrix[1:2])[0][0]
        return round(sim * 100)
    except ValueError:
        return 0


def score_candidate(api_key, model, jd_text, job_title, resume_text):
    """Try Groq first; fall back to TF-IDF on any exception."""
    if api_key:
        try:
            return score_with_groq(api_key, model, jd_text, job_title, resume_text), "Groq LLM"
        except Exception:
            pass  # fall through to local scoring
    return score_with_tfidf(jd_text, resume_text), "Local TF-IDF (fallback)"


def score_to_stars(score):
    if score >= 90:
        return "★★★★★"
    elif score >= 75:
        return "★★★★☆"
    elif score >= 60:
        return "★★★☆☆"
    elif score >= 40:
        return "★★☆☆☆"
    else:
        return "★☆☆☆☆"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🎯 AI Candidate Screening Portal")
st.caption(
    "Upload resumes you've already sourced, paste the JD, and get instant "
    "AI match scores, star ratings, and a clean Excel export."
)

with st.sidebar:
    st.header("⚙️ Settings")
    groq_key = st.text_input("Groq API Key", type="password", help="Leave blank to use local matching only.")
    groq_model = st.text_input("Groq model", value=GROQ_MODEL_DEFAULT)
    st.markdown("---")
    st.caption(
        "If the Groq API key is missing, invalid, or the request fails for "
        "any reason, the app automatically falls back to a free local "
        "TF-IDF keyword-matching engine — no interruption to your workflow."
    )

col1, col2 = st.columns(2)
with col1:
    job_title = st.text_input("Job Title", placeholder="e.g. Senior Backend Engineer")
with col2:
    st.write("")

jd_text = st.text_area("Paste Job Description (JD)", height=200, placeholder="Paste the full JD here...")

uploaded_files = st.file_uploader(
    "Upload candidate resumes (PDF or DOCX) — multiple files allowed",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

run = st.button("🚀 Screen Candidates", type="primary", disabled=not (jd_text and uploaded_files))

if run:
    results = []
    progress = st.progress(0.0, text="Starting screening...")

    for i, f in enumerate(uploaded_files):
        progress.progress((i) / len(uploaded_files), text=f"Processing {f.name}...")
        resume_text = extract_text(f)
        name, email, phone = extract_contact_info(resume_text)
        score, engine_used = score_candidate(groq_key, groq_model, jd_text, job_title, resume_text)
        stars = score_to_stars(score)
        results.append(
            {
                "Candidate Name": name,
                "Email ID": email,
                "Phone Number": phone,
                "Match Score (%)": score,
                "Rating": stars,
                "_engine": engine_used,
                "_source_file": f.name,
            }
        )

    progress.progress(1.0, text="Done!")
    st.session_state["results"] = results

if "results" in st.session_state and st.session_state["results"]:
    results = st.session_state["results"]
    df_display = pd.DataFrame(results).sort_values("Match Score (%)", ascending=False)

    st.subheader("📋 Screening Results")
    st.dataframe(
        df_display[["Candidate Name", "Email ID", "Phone Number", "Match Score (%)", "Rating", "_source_file", "_engine"]]
        .rename(columns={"_source_file": "Source File", "_engine": "Scoring Engine"}),
        use_container_width=True,
        hide_index=True,
    )

    # Export dataframe: ONLY the 5 required columns
    export_df = df_display[["Candidate Name", "Email ID", "Phone Number", "Match Score (%)", "Rating"]]

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="Candidates")
    excel_buffer.seek(0)

    st.download_button(
        label="⬇️ Download Excel (Name, Email, Phone, Score, Rating)",
        data=excel_buffer,
        file_name=f"candidate_screening_{job_title or 'results'}.xlsx".replace(" ", "_"),
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
else:
    st.info("Upload resumes and click **Screen Candidates** to see results here.")
