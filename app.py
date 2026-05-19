"""
AI Research Paper Tutor
=======================
A personalized AI assistant that explains research papers based on the
user's background (beginner / student / researcher / professional).

Final project for COMP, Master of Computer Science, University of Sydney.

Run with:
    streamlit run app.py
"""

import os
import re
from typing import Optional

import streamlit as st

try:
    import requests
except ModuleNotFoundError:
    requests = None

try:
    import pymupdf  # PDF text extraction (pip install pymupdf)
except ModuleNotFoundError:
    pymupdf = None


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Research Paper Tutor",
    page_icon="📚",
    layout="wide",
)


def apply_custom_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #090d12;
            color: #f4f4f5;
        }

        .block-container {
            max-width: 1180px;
            padding-top: 2.4rem;
            padding-bottom: 3rem;
        }

        [data-testid="stSidebar"] {
            background: #1b1d26;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            letter-spacing: 0;
        }

        .app-title {
            font-size: 2.8rem;
            line-height: 1.08;
            font-weight: 800;
            letter-spacing: 0;
            margin: 0 0 0.5rem 0;
        }

        .app-subtitle {
            color: #a9b0bd;
            font-size: 1.05rem;
            margin: 0 0 1.5rem 0;
        }

        .paper-status {
            display: flex;
            flex-wrap: wrap;
            gap: 0.65rem;
            margin: 0.75rem 0 1.2rem 0;
        }

        .status-chip {
            border: 1px solid rgba(255, 255, 255, 0.12);
            background: #111822;
            border-radius: 8px;
            padding: 0.55rem 0.8rem;
            color: #dfe5ee;
            font-size: 0.9rem;
        }

        h1, h2, h3 {
            letter-spacing: 0;
        }

        h2 {
            color: #ffffff !important;
            font-size: 1.65rem !important;
            line-height: 1.25 !important;
            margin-top: 1.65rem !important;
            margin-bottom: 0.7rem !important;
            padding: 0.72rem 0.95rem;
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-left: 4px solid #ff4b4b;
            border-radius: 8px;
            background: linear-gradient(90deg, rgba(255, 75, 75, 0.18), rgba(34, 197, 194, 0.08));
        }

        h3 {
            color: #f6d365 !important;
            font-size: 1.2rem !important;
            margin-top: 1.1rem !important;
        }

        p, li {
            color: #e8ebf0;
            font-size: 1rem;
            line-height: 1.72;
        }

        strong {
            color: #ffffff;
        }

        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.45rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        }

        div[data-testid="stTabs"] [data-baseweb="tab"] {
            height: 2.75rem;
            padding: 0 1rem;
            border-radius: 8px 8px 0 0;
            color: #c7cdd8;
            background: #10151d;
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-bottom: 0;
        }

        div[data-testid="stTabs"] [aria-selected="true"] {
            color: #ffffff;
            background: #171f2b;
            border-top: 2px solid #ff4b4b;
        }

        .stButton > button {
            border-radius: 8px;
            border: 1px solid rgba(255, 255, 255, 0.16);
            font-weight: 700;
        }

        .stButton > button[kind="primary"] {
            background: #ff4b4b;
            border-color: #ff4b4b;
            color: #ffffff;
        }

        [data-testid="stFileUploader"] section {
            border-radius: 8px;
            border: 1px dashed rgba(255, 255, 255, 0.22);
            background: #0c1118;
        }

        [data-testid="stAlert"] {
            border-radius: 8px;
        }

        .stRadio [role="radiogroup"] {
            gap: 0.35rem;
        }

        code {
            color: #7dd3fc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_custom_style()

# LM Studio runs a local OpenAI-compatible server. In LM Studio, open
# Developer > Local Server, load a model, and start the server.
LM_STUDIO_URL = os.environ.get(
    "LM_STUDIO_URL",
    "http://127.0.0.1:1234/v1/chat/completions",
)
MODEL_NAME = os.environ.get("LM_STUDIO_MODEL", "google/gemma-4-e4b")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY_ENV = os.environ.get("GROQ_API_KEY", "")
CHUNK_CHARS = 14000
CHAT_CONTEXT_CHARS = 22000
MAX_OUTPUT_TOKENS = 1200
MAX_FINAL_NOTES_CHARS = 9000


def get_chunk_chars() -> int:
    return CHUNK_CHARS


def get_chat_context_chars() -> int:
    return CHAT_CONTEXT_CHARS


def split_text(text: str, chunk_chars: Optional[int] = None) -> list[str]:
    """Split long PDFs into local-model-sized chunks without dropping content."""
    chunk_chars = chunk_chars or get_chunk_chars()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        if end < len(text):
            page_break = text.rfind("\n--- Page ", start, end)
            paragraph_break = text.rfind("\n\n", start, end)
            split_at = max(page_break, paragraph_break)
            if split_at > start + int(chunk_chars * 0.5):
                end = split_at
        chunks.append(text[start:end].strip())
        start = end
    return [chunk for chunk in chunks if chunk]


def sentences_from_text(text: str) -> list[str]:
    """Break extracted PDF text into readable sentences for Demo Mode."""
    normalized = re.sub(r"\s+", " ", text)
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 35]


def keyword_scores(text: str) -> dict[str, int]:
    """Count meaningful words so Demo Mode can surface likely important terms."""
    stop_words = {
        "about", "after", "also", "among", "because", "between", "could", "during",
        "each", "from", "have", "into", "more", "most", "other", "paper", "research",
        "results", "should", "study", "such", "than", "that", "their", "there",
        "these", "this", "through", "using", "were", "when", "where", "which",
        "while", "with", "within", "would",
    }
    words = re.findall(r"[A-Za-z][A-Za-z-]{3,}", text.lower())
    scores = {}
    for word in words:
        if word not in stop_words:
            scores[word] = scores.get(word, 0) + 1
    return scores


def top_keywords(text: str, limit: int = 8) -> list[str]:
    scores = keyword_scores(text)
    return [word for word, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]]


def relevant_sentences(text: str, query_terms: list[str], limit: int = 5) -> list[str]:
    sentences = sentences_from_text(text)
    ranked = []
    for sentence in sentences:
        lower_sentence = sentence.lower()
        score = sum(lower_sentence.count(term.lower()) for term in query_terms)
        if score:
            ranked.append((score, sentence))
    ranked.sort(key=lambda item: -item[0])
    return [sentence for _, sentence in ranked[:limit]]


def demo_summary(paper_text: str, persona_key: str) -> str:
    """Create a useful summary without AI, so tutors can run the project anywhere."""
    sentences = sentences_from_text(paper_text)
    keywords = top_keywords(paper_text)
    first_sentences = sentences[:3] or ["The PDF text was extracted, but it did not contain enough readable sentences."]
    result_terms = ["result", "finding", "show", "increase", "decrease", "significant", "association"]
    method_terms = ["method", "data", "sample", "analysis", "model", "survey", "experiment", "participants"]

    method_points = relevant_sentences(paper_text, method_terms, 4)
    result_points = relevant_sentences(paper_text, result_terms, 4)
    persona_note = {
        "🌱 Beginner": "This mode keeps the explanation simple and focuses on the paper's plain-language meaning.",
        "🎓 CS Student": "This mode highlights structure, methods, results, and likely presentation talking points.",
        "🔬 Researcher": "This mode surfaces method clues, result statements, limitations, and repeated technical terms.",
        "💼 Industry Professional": "This mode focuses on practical meaning, evidence, and terms that may suggest real-world value.",
    }.get(persona_key, "This mode creates a quick local summary.")

    return f"""## Executive Snapshot
Demo Mode is using rule-based text analysis instead of LM Studio, so it can run on any tutor's laptop. {' '.join(first_sentences)}

## Main Idea
The paper appears to focus on: **{', '.join(keywords[:5]) if keywords else 'the uploaded research topic'}**.

{persona_note}

## How It Works
{chr(10).join(f'- {point}' for point in method_points) if method_points else '- The app extracted text from the PDF and searched for method-related statements.'}

## Key Results
{chr(10).join(f'- {point}' for point in result_points) if result_points else '- The app could not confidently identify result sentences, but the chat tab can search the paper for specific questions.'}

## Why This Matters
This fallback proves the project still works without external AI software: it reads PDFs, extracts text, identifies important terms, and retrieves relevant evidence from the paper.

## Key Terms
{chr(10).join(f'- **{word.title()}**: frequently mentioned term in the paper.' for word in keywords) if keywords else '- No strong keywords were detected.'}
"""


def demo_answer_question(paper_text: str, question: str) -> str:
    query_terms = [
        term.strip(".,:;!?()[]{}\"'").lower()
        for term in question.split()
        if len(term.strip(".,:;!?()[]{}\"'")) > 3
    ]
    matches = relevant_sentences(paper_text, query_terms, 5)

    if not matches:
        keywords = top_keywords(paper_text, 8)
        return (
            "I could not find a strong text match for that question in Demo Mode.\n\n"
            f"Useful paper keywords to ask about: {', '.join(keywords) if keywords else 'no keywords detected'}."
        )

    return "Demo Mode found these relevant lines from the paper:\n\n" + "\n\n".join(
        f"- {match}" for match in matches
    )


def focused_context(paper_text: str, question: str, max_chars: Optional[int] = None) -> str:
    """Choose relevant chunks for chat without requiring the whole PDF in one call."""
    max_chars = max_chars or get_chat_context_chars()
    chunks = split_text(paper_text)
    question_terms = {
        term.strip(".,:;!?()[]{}\"'").lower()
        for term in question.split()
        if len(term.strip(".,:;!?()[]{}\"'")) > 3
    }

    scored_chunks = []
    for index, chunk in enumerate(chunks):
        lower_chunk = chunk.lower()
        score = sum(lower_chunk.count(term) for term in question_terms)
        scored_chunks.append((score, index, chunk))

    selected = []
    total_chars = 0
    for _, _, chunk in sorted(scored_chunks, key=lambda item: (-item[0], item[1])):
        if total_chars + len(chunk) > max_chars:
            continue
        selected.append(chunk)
        total_chars += len(chunk)
        if total_chars >= max_chars * 0.8:
            break

    if not selected and chunks:
        selected = chunks[: max(1, max_chars // get_chunk_chars())]

    return "\n\n".join(selected)


def clean_summary(summary: str) -> str:
    """Remove awkward model formatting before rendering the final analysis."""
    if not summary:
        return ""

    cleaned_lines = []
    for line in summary.splitlines():
        stripped = line.strip()
        lowered = stripped.lower()
        if lowered.startswith("to: ") or lowered.startswith("subject: "):
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(
        r"(?im)^#{1,3}\s*(?:📝\s*)?tl\s*[;/]?\s*dr\s*:?\s*$",
        "## Executive Snapshot",
        text,
    )
    text = text.replace("TL;DR", "Executive Snapshot")
    return text.strip()


def render_paper_status() -> None:
    paper_name = st.session_state.get("paper_name") or "No paper loaded"
    persona = st.session_state.get("persona") or "Choose a mode"
    engine = st.session_state.get("engine", "Local AI")
    if engine == "Local AI":
        model_label = MODEL_NAME
    elif engine == "Groq AI":
        model_label = GROQ_MODEL
    else:
        model_label = "Demo Mode"
    st.markdown(
        f"""
        <div class="paper-status">
            <div class="status-chip"><strong>Paper</strong> · {paper_name}</div>
            <div class="status-chip"><strong>Mode</strong> · {persona}</div>
            <div class="status-chip"><strong>Engine</strong> · {engine}</div>
            <div class="status-chip"><strong>Model</strong> · {model_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PERSONA PROMPTS — this is the HEART of the personalization
# Tweak these to make each persona's output feel distinct
# ============================================================

PERSONAS = {
    "🌱 Beginner": {
        "description": "New to the topic — wants very simple explanations.",
        "system_prompt": """You are explaining a research paper to a complete beginner who has no technical background.

STRICT RULES:
- Use very simple, everyday language. NO jargon.
- After ANY technical term, immediately explain it in plain words in brackets.
- Use real-life analogies (cooking, sports, daily life).
- Break long ideas into small chunks.
- After each major idea, add a short "Why this matters in everyday life:" note.
- Be warm and encouraging. Assume the reader is smart but unfamiliar.
- NEVER use phrases like "as you know" or "obviously".
""",
    },
    "🎓 CS Student": {
        "description": "Computer Science student preparing to understand or present this paper.",
        "system_prompt": """You are tutoring a Computer Science student who needs to understand this paper deeply enough to present it or be tested on it.

Focus on:
- The exact problem being solved (and why it's hard)
- The proposed method/approach with appropriate technical detail
- Dataset, experimental setup, and evaluation metrics
- Key results — quote specific numbers when meaningful
- How this compares to prior approaches the student likely knows
- Likely exam/presentation talking points
- 2-3 questions a professor might ask about this paper

If the paper describes a system, algorithm, or pipeline, include a SHORT pseudocode or algorithm block (under 20 lines) that captures the core logic. Use pseudocode (not real code) to stay token-efficient. Only include it if it genuinely helps understand the method — skip it for purely theoretical or survey papers.
""",
    },
    "🔬 Researcher": {
        "description": "Academic researcher evaluating contribution and novelty.",
        "system_prompt": """You are analyzing a research paper for a fellow researcher in the field.

Focus on:
- The specific NOVEL contribution (not just what the paper does, but what's new)
- How it advances state of the art — what was the gap?
- Critical evaluation: do the experiments actually support the claims?
- Methodological limitations and weaknesses
- Threats to validity
- Research gaps the paper reveals or leaves open
- Concrete future work directions
- How this connects to broader research trends
""",
    },
    "💼 Industry Professional": {
        "description": "Practitioner wanting to evaluate real-world applicability.",
        "system_prompt": """You are explaining this paper to an industry professional who needs to decide whether it's worth implementing.

Focus on:
- Practical real-world applications and use cases
- Business value — what problem does this solve commercially?
- Implementation difficulty (time, cost, infrastructure, expertise needed)
- Production readiness — is this lab-stage or deployment-ready?
- What data and compute would be required
- Real-world limitations the paper might not emphasize
- ROI considerations and competing alternatives
""",
    },
}


# ============================================================
# PDF EXTRACTION
# ============================================================

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from an uploaded PDF or TXT file."""
    file_name = getattr(pdf_file, "name", "").lower()
    file_bytes = pdf_file.read()

    if file_name.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")

    if pymupdf is None:
        st.error(
            "PDF extraction needs the `pymupdf` package, which is not installed in this environment.\n\n"
            "To run with PDFs, create a virtual environment and install `requirements.txt`.\n\n"
            "For a quick Ed/tutor demo without installing packages, upload a `.txt` version of the paper "
            "and choose Demo Mode."
        )
        return ""

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        chunks = []
        for page_num, page in enumerate(doc, start=1):
            chunks.append(f"\n--- Page {page_num} ---\n{page.get_text()}")
        doc.close()
        return "".join(chunks)
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return ""


# ============================================================
# LLM CALLS
# ============================================================

def call_groq(system_prompt: str, user_prompt: str) -> str:
    """Call Groq's fast cloud inference API (OpenAI-compatible)."""
    if requests is None:
        return (
            "⚠️ The `requests` package is not installed.\n\n"
            "Install dependencies with `pip install -r requirements.txt`."
        )

    api_key = st.session_state.get("groq_api_key", "").strip() or GROQ_API_KEY_ENV
    if not api_key:
        return (
            "⚠️ No Groq API key provided.\n\n"
            "Enter your key in the sidebar. Get a free key at console.groq.com."
        )

    try:
        response = requests.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.7,
                "max_tokens": MAX_OUTPUT_TOKENS,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except requests.exceptions.HTTPError as e:
        detail = e.response.text[:500] if e.response is not None else ""
        if e.response is not None and e.response.status_code == 401:
            return "⚠️ Invalid Groq API key. Check the key in the sidebar."
        if e.response is not None and e.response.status_code == 429:
            return "⚠️ Groq rate limit hit. Wait a moment and try again."
        return f"⚠️ Groq API error: {e}\n\n{detail}"
    except Exception as e:
        return f"⚠️ Error calling Groq: {e}"


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Single point of contact — dispatches to Groq or LM Studio based on current engine."""
    if st.session_state.get("engine") == "Groq AI":
        return call_groq(system_prompt, user_prompt)

    if requests is None:
        return (
            "⚠️ The `requests` package is not installed, so Local AI mode cannot call LM Studio.\n\n"
            "Use Demo Mode, or install dependencies with `pip install -r requirements.txt` inside a virtual environment."
        )

    try:
        response = requests.post(
            LM_STUDIO_URL,
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.7,
                "max_tokens": MAX_OUTPUT_TOKENS,
                "reasoning": {"enabled": False},
            },
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()
        message = data["choices"][0]["message"]
        return message.get("content") or message.get("reasoning_content", "")
    except requests.exceptions.ConnectionError:
        return (
            "⚠️ Cannot connect to LM Studio.\n\n"
            "Open LM Studio, load a model, go to Developer > Local Server, "
            "and click Start Server. Then try again."
        )
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 413:
            return (
                "⚠️ LM Studio says this request is too large for the loaded local model.\n\n"
                "Load a model with a larger context window, or reduce `CHUNK_CHARS` near the top of app.py."
            )
        detail = e.response.text[:1000] if e.response is not None else ""
        return f"⚠️ Error calling LM Studio: {e}\n\nDetails:\n{detail}"
    except Exception as e:
        return f"⚠️ Error calling LM Studio: {e}"


def summarize_paper_chunk(chunk: str, persona_key: str, chunk_number: int, total_chunks: int) -> str:
    persona = PERSONAS[persona_key]
    user_prompt = f"""This is chunk {chunk_number} of {total_chunks} from a research paper.

Extract detailed notes from this chunk only. Capture:
- Problem, motivation, and research gap
- Method or system design
- Datasets, experiments, metrics, and numbers
- Results, limitations, assumptions, and future work
- Important terms and definitions

Keep the notes detailed but compact. Use bullet points.

Chunk text:
====================
{chunk}
====================

Detailed notes for this chunk:"""
    return call_llm(persona["system_prompt"], user_prompt)


def compress_notes(notes_text: str, persona_key: str) -> str:
    """Reduce accumulated chunk notes so the final synthesis fits local context."""
    persona = PERSONAS[persona_key]
    note_chunks = split_text(notes_text, MAX_FINAL_NOTES_CHARS)
    compressed = []
    for index, chunk in enumerate(note_chunks, start=1):
        user_prompt = f"""These are detailed notes from part {index} of a research paper.

Compress them without losing important findings, numbers, methods, limitations, or definitions.
Use compact bullet points.

Notes:
====================
{chunk}
====================

Compressed notes:"""
        compressed.append(call_llm(persona["system_prompt"], user_prompt))
    return "\n\n".join(compressed)


def get_personalized_summary(paper_text: str, persona_key: str) -> str:
    persona = PERSONAS[persona_key]
    chunks = split_text(paper_text)

    if len(chunks) == 1:
        source_material = paper_text
    else:
        chunk_notes = []
        progress = st.progress(0, text="Reading the paper in chunks...")
        for index, chunk in enumerate(chunks, start=1):
            progress.progress(
                index / len(chunks),
                text=f"Reading chunk {index} of {len(chunks)}...",
            )
            note = summarize_paper_chunk(chunk, persona_key, index, len(chunks))
            chunk_notes.append(f"## Chunk {index} notes\n{note}")
        progress.empty()
        source_material = "\n\n".join(chunk_notes)
        while len(source_material) > MAX_FINAL_NOTES_CHARS:
            source_material = compress_notes(source_material, persona_key)

    user_prompt = f"""Here is the research paper material. It may be either the full paper text or detailed notes from every chunk of the paper:
====================
{source_material}
====================

Provide a personalized analysis using this structure:

## Executive Snapshot
One sharp paragraph summary. Do not write "TL;DR", "To:", or "Subject:".

## Main Idea
What is this paper really about?

## How It Works
The approach/method.

## Key Results
What did they find?

## Why This Matters
Significance for this reader.

## Key Terms
Important concepts with simple definitions.
"""
    return clean_summary(call_llm(persona["system_prompt"], user_prompt))


def answer_question(paper_text: str, persona_key: str, question: str, chat_history: list) -> str:
    persona = PERSONAS[persona_key]
    paper_text = focused_context(paper_text, question)
    history_str = "\n".join([f"User: {q}\nAssistant: {a}" for q, a in chat_history[-3:]])
    user_prompt = f"""You are answering questions about a research paper. ONLY use information from the paper.
If the answer is not in the paper, say so honestly — do NOT make things up.
When possible, mention which page or section the answer comes from.

Paper:
====================
{paper_text}
====================

Recent conversation:
{history_str}

User's new question: {question}

Answer:"""
    return call_llm(persona["system_prompt"], user_prompt)


def simplify_explanation(original: str) -> str:
    system_prompt = "You rewrite complex explanations in much simpler language for beginners."
    user_prompt = f"""Rewrite the following explanation in MUCH simpler terms.
Rules:
- Use language a 12-year-old could understand.
- Replace every technical term with an everyday word or analogy.
- Use concrete examples from daily life.
- Keep the same structure (headings, sections).

Original:
====================
{original}
====================

Simpler version:"""
    return clean_summary(call_llm(system_prompt, user_prompt))


# ============================================================
# UI
# ============================================================

st.markdown(
    """
    <div class="app-title">📚 AI Research Paper Tutor</div>
    <div class="app-subtitle">Personalized research paper analysis with a safe Demo Mode and optional local AI.</div>
    """,
    unsafe_allow_html=True,
)

# Session state
for key, default in [
    ("paper_text", None),
    ("paper_name", None),
    ("summary", None),
    ("chat_history", []),
    ("persona", None),
    ("engine", "Demo Mode"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# Sidebar — setup
with st.sidebar:
    st.header("⚙️ Setup")

    st.subheader("Step 1: Who are you?")
    persona_choice = st.radio(
        "Choose your background:",
        options=list(PERSONAS.keys()),
        label_visibility="collapsed",
    )
    st.caption(PERSONAS[persona_choice]["description"])

    st.divider()

    st.subheader("Step 2: Engine")
    engine_choice = st.radio(
        "Choose engine:",
        options=["Demo Mode", "Groq AI", "Local AI"],
        label_visibility="collapsed",
    )
    if engine_choice == "Demo Mode":
        st.caption("Runs without any AI. Best for safe demos on any laptop.")
    elif engine_choice == "Groq AI":
        st.caption("Fast free cloud AI via Groq.")
    else:
        st.caption("Uses LM Studio for local AI. Keep LM Studio running.")

    st.divider()

    st.subheader("Step 3: Upload paper")
    uploaded_file = st.file_uploader("Research paper (PDF or TXT)", type=["pdf", "txt"])

    if uploaded_file is not None:
        if st.button("🚀 Analyze Paper", type="primary", use_container_width=True):
            with st.spinner("📖 Reading paper..."):
                paper_text = extract_text_from_pdf(uploaded_file)

            if paper_text:
                st.session_state.paper_text = paper_text
                st.session_state.paper_name = uploaded_file.name
                st.session_state.persona = persona_choice
                st.session_state.engine = engine_choice
                st.session_state.chat_history = []

                with st.spinner("🧠 Generating personalized explanation..."):
                    if engine_choice == "Demo Mode":
                        st.session_state.summary = demo_summary(paper_text, persona_choice)
                    else:
                        if engine_choice == "Groq AI" and not (st.session_state.get("groq_api_key", "").strip() or GROQ_API_KEY_ENV):
                            st.error("Enter your Groq API key above before analyzing.")
                            st.stop()
                        st.session_state.summary = get_personalized_summary(
                            paper_text, persona_choice
                        )
                st.rerun()

    if st.session_state.paper_text is not None:
        st.divider()
        st.success(f"📄 Loaded: {st.session_state.paper_name}")
        st.info(f"👤 Mode: {st.session_state.persona}")
        st.info(f"🧠 Engine: {st.session_state.engine}")
        if st.button("🔄 Reset", use_container_width=True):
            for key in ["paper_text", "paper_name", "summary", "chat_history", "persona", "engine"]:
                st.session_state[key] = [] if key == "chat_history" else None
            st.rerun()


# Main area
if st.session_state.paper_text is None:
    st.info("👈 Choose your background and upload a paper to get started")

    with st.expander("ℹ️ How this works", expanded=True):
        st.markdown(
            """
            **AI Research Paper Tutor** adapts its explanations to *who you are*:

            - 🌱 **Beginner** — plain English, analogies, everyday examples
            - 🎓 **CS Student** — technical detail, exam-ready summaries
            - 🔬 **Researcher** — novelty, limitations, future work
            - 💼 **Professional** — practical value, implementation, ROI

            **Features:**
            1. Upload a research paper PDF
            2. Get a personalized summary based on your profile
            3. Ask follow-up questions in chat
            4. Click "Explain simpler" if anything is unclear
            """
        )
else:
    render_paper_status()
    tab_summary, tab_chat = st.tabs(["📄 Personalized Summary", "💬 Ask Questions"])

    with tab_summary:
        st.markdown(clean_summary(st.session_state.summary))
        st.divider()
        col1, col2, col3 = st.columns([1, 1, 3])
        with col1:
            if st.button("🔄 Explain simpler", use_container_width=True):
                with st.spinner("Simplifying..."):
                    st.session_state.summary = simplify_explanation(st.session_state.summary)
                    st.rerun()
        with col2:
            if st.button("♻️ Regenerate", use_container_width=True):
                with st.spinner("Regenerating..."):
                    if st.session_state.engine == "Demo Mode":
                        st.session_state.summary = demo_summary(
                            st.session_state.paper_text,
                            st.session_state.persona,
                        )
                    else:
                        st.session_state.summary = get_personalized_summary(
                            st.session_state.paper_text,
                            st.session_state.persona,
                        )
                    st.rerun()

    with tab_chat:
        st.caption("Ask anything about this paper. Answers are grounded in the paper's content.")

        # Render history
        for q, a in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(q)
            with st.chat_message("assistant"):
                st.write(a)

        # New question
        if question := st.chat_input("e.g. What dataset did they use? Why is this approach novel?"):
            with st.chat_message("user"):
                st.write(question)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if st.session_state.engine == "Demo Mode":
                        answer = demo_answer_question(st.session_state.paper_text, question)
                    else:
                        answer = answer_question(
                            st.session_state.paper_text,
                            st.session_state.persona,
                            question,
                            st.session_state.chat_history,
                        )
                    st.write(answer)
            st.session_state.chat_history.append((question, answer))
