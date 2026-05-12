"""
app.py — Government Exam Finder AI
Unit IV + V: LLM + Full RAG Pipeline
Gradio UI with dark theme, 5 tabs, cosine chart, heatmap, n-gram chart
Run: python app.py  →  http://localhost:7860
"""

import os
import re
import string
from collections import Counter
from dotenv import load_dotenv

import gradio as gr
import pandas as pd
import numpy as np
import nltk

for pkg in ["punkt", "stopwords", "punkt_tab"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.util import ngrams

load_dotenv()

# ── Local imports ────────────────────────────────────────────
from utils.rag_pipeline import (
    build_index, is_ready,
    rag_exam_finder, rag_roadmap,
    get_all_exam_names, get_embeddings_sample, get_all_exams_df,
)
from utils.charts import (
    plot_cosine_similarity,
    plot_ngram_frequency,
    plot_embedding_heatmap,
)

STOP_WORDS = set(stopwords.words("english"))

# ─────────────────────────────────────────────────────────────
# NLP helpers (Unit II used in the NLP Analysis tab)
# ─────────────────────────────────────────────────────────────
def _clean_tokens(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"\(.*?\)", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 2]


def _ngram_counts(tokens: list[str], n: int) -> dict:
    ng = list(ngrams(tokens, n))
    return dict(Counter([" ".join(g) for g in ng]).most_common(15))


# ─────────────────────────────────────────────────────────────
# Tab 1 callbacks: Build Index
# ─────────────────────────────────────────────────────────────
def handle_build_index(progress=gr.Progress()):
    progress(0, desc="Starting…")
    msg = build_index(progress_callback=lambda v, d: progress(v, desc=d))
    status_color = "🟢" if "✅" in msg else "🔴"
    return f"{status_color} {msg}"


# ─────────────────────────────────────────────────────────────
# Tab 2 callbacks: Exam Finder
# ─────────────────────────────────────────────────────────────
def handle_find_exams(age, gender, category, state,
                       qualification, stream, goal,
                       study_hours, coaching, attempts):
    if not is_ready():
        return ("⚠️ Please build the knowledge base first (go to the **Setup** tab).",
                None, "")

    profile = {
        "age": int(age), "gender": gender, "category": category,
        "state": state, "qualification": qualification, "stream": stream,
        "goal": goal, "daily_study_hours": int(study_hours),
        "coaching_type": coaching, "previous_attempts": int(attempts),
    }

    try:
        llm_answer, retrieved, scores = rag_exam_finder(profile)
    except RuntimeError as e:
        return str(e), None, ""

    exam_names = [d["exam_name"] for d in retrieved]
    fig = plot_cosine_similarity(exam_names, scores)

    # Build a summary table string
    table_rows = []
    for d, s in zip(retrieved, scores):
        table_rows.append(
            f"| **{d['exam_name']}** | {d['exam_category']} | "
            f"{d['exam_min_age']}–{d['exam_max_age']} yrs | "
            f"{d['min_qualification_required']} | "
            f"₹{d['salary_min_inr']:,}–₹{d['salary_max_inr']:,} | "
            f"{s:.3f} |"
        )
    header = (
        "| Exam | Category | Age | Qualification | Salary | Score |\n"
        "|------|----------|-----|---------------|--------|-------|\n"
    )
    table_md = header + "\n".join(table_rows)

    return llm_answer, fig, table_md


# ─────────────────────────────────────────────────────────────
# Tab 3 callbacks: Roadmap Generator
# ─────────────────────────────────────────────────────────────
def handle_roadmap(age, gender, category, state,
                   qualification, stream, goal,
                   study_hours, coaching, attempts, target_exam):
    if not is_ready():
        return "⚠️ Please build the knowledge base first (go to the **Setup** tab)."
    if not target_exam:
        return "⚠️ Please enter the name of the exam you want a roadmap for."

    profile = {
        "age": int(age), "gender": gender, "category": category,
        "state": state, "qualification": qualification, "stream": stream,
        "goal": goal, "daily_study_hours": int(study_hours),
        "coaching_type": coaching, "previous_attempts": int(attempts),
    }
    return rag_roadmap(profile, target_exam)


def refresh_exam_list():
    names = get_all_exam_names()
    return gr.Dropdown(choices=names, value=names[0] if names else None)


# ─────────────────────────────────────────────────────────────
# Tab 4 callbacks: NLP Analysis (Unit II + III)
# ─────────────────────────────────────────────────────────────
def handle_nlp_analysis(custom_text: str, n_val: int):
    if not custom_text.strip():
        custom_text = (
            "UPSC Civil Services examination conducted by Union Public Service Commission. "
            "SSC CGL recruitment for central government posts. IBPS PO banking sector jobs. "
            "GATE engineering PSU recruitment. NDA defence academy military service. "
            "Government job preparation requires general awareness quantitative aptitude reasoning."
        )

    # Tokenization
    sentences = sent_tokenize(custom_text)
    words     = word_tokenize(custom_text)

    # Clean
    tokens = _clean_tokens(custom_text)

    # N-grams
    ng_counts = _ngram_counts(tokens, int(n_val))
    ngram_fig = plot_ngram_frequency(ng_counts, f"Top {n_val}-grams")

    # Embeddings heatmap
    names, embs = get_embeddings_sample()
    heat_fig = plot_embedding_heatmap(names, embs)

    stats_md = (
        f"**📝 Text Statistics**\n\n"
        f"- Sentences: **{len(sentences)}**\n"
        f"- Total words: **{len(words)}**\n"
        f"- After cleaning: **{len(tokens)}** tokens\n"
        f"- Unique tokens: **{len(set(tokens))}**\n\n"
        f"**🔡 Sample tokens (first 20):**\n\n"
        f"`{' | '.join(tokens[:20])}`\n\n"
        f"**📊 Top {n_val}-grams:**\n\n"
        + "\n".join([f"- `{k}` → {v}" for k, v in list(ng_counts.items())[:8]])
    )
    return stats_md, ngram_fig, heat_fig


# ─────────────────────────────────────────────────────────────
# Tab 5 callbacks: All Exams
# ─────────────────────────────────────────────────────────────
def handle_show_all_exams():
    df = get_all_exams_df()
    if df.empty:
        return None
    df = df.rename(columns={
        "exam_name": "Exam", "exam_category": "Category",
        "conducting_body": "Body", "exam_min_age": "Min Age",
        "exam_max_age": "Max Age", "min_qualification_required": "Qualification",
        "eligible_streams": "Streams", "difficulty_level": "Difficulty",
        "salary_min_inr": "Min Salary ₹", "salary_max_inr": "Max Salary ₹",
        "vacancy_approx": "Vacancies", "notification_month": "Notif. Month",
        "exam_month": "Exam Month", "official_website": "Website",
    })
    return df


# ─────────────────────────────────────────────────────────────
# Custom CSS for excellent dark UI
# ─────────────────────────────────────────────────────────────
CUSTOM_CSS = """
/* ── Base ── */
body, .gradio-container {
    background: #0f172a !important;
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}

/* ── Tab bar ── */
.tab-nav button {
    background: #1e293b !important;
    color: #94a3b8 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px 8px 0 0 !important;
    padding: 10px 20px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    transition: all 0.2s !important;
}
.tab-nav button.selected, .tab-nav button:hover {
    background: #3b82f6 !important;
    color: #fff !important;
    border-color: #3b82f6 !important;
}

/* ── Inputs ── */
input, textarea, select,
.gr-input, .gr-textarea,
input[type="number"] {
    background: #1e293b !important;
    color: #f1f5f9 !important;
    border: 1px solid #334155 !important;
    border-radius: 8px !important;
}
input:focus, textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.25) !important;
}

/* ── Dropdown ── */
.gr-dropdown select, .wrap select {
    background: #1e293b !important;
    color: #f1f5f9 !important;
}

/* ── Labels ── */
label span, .gr-form label, .block label span {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
}

/* ── Buttons ── */
.gr-button-primary, button.primary {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 12px 24px !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.4) !important;
    transition: all 0.2s !important;
    cursor: pointer !important;
}
.gr-button-primary:hover, button.primary:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.55) !important;
}
.gr-button-secondary, button.secondary {
    background: #1e293b !important;
    color: #94a3b8 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    transition: all 0.2s !important;
}
.gr-button-secondary:hover, button.secondary:hover {
    border-color: #3b82f6 !important;
    color: #3b82f6 !important;
}

/* ── Markdown / output text boxes ── */
.gr-markdown, .gr-textbox, .output-markdown {
    background: #1e293b !important;
    color: #e2e8f0 !important;
    border: 1px solid #334155 !important;
    border-radius: 10px !important;
    padding: 14px !important;
}
.gr-markdown h1, .gr-markdown h2, .gr-markdown h3 { color: #7dd3fc !important; }
.gr-markdown strong { color: #a5f3fc !important; }
.gr-markdown code {
    background: #0f172a !important;
    color: #86efac !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
}

/* ── Dataframe ── */
.gr-dataframe table {
    background: #1e293b !important;
    color: #e2e8f0 !important;
}
.gr-dataframe th {
    background: #0f172a !important;
    color: #7dd3fc !important;
    font-weight: 700 !important;
}
.gr-dataframe tr:nth-child(even) { background: #162032 !important; }

/* ── Accordion ── */
.gr-accordion { border: 1px solid #334155 !important; border-radius: 10px !important; }
.gr-accordion .label-wrap { background: #1e293b !important; }

/* ── Slider ── */
input[type="range"] { accent-color: #3b82f6 !important; }

/* ── Panel / Group borders ── */
.gr-group, .gr-box {
    background: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
}

/* ── Status / info boxes ── */
.status-box {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #1e3a5f 0%, #1a1a3e 50%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 8px;
    text-align: center;
}
"""

# ─────────────────────────────────────────────────────────────
# Profile input widgets (reused across Tab 2 and Tab 3)
# ─────────────────────────────────────────────────────────────
QUALIFICATIONS = [
    "Class 10 (Matriculation)", "Class 12 PCM", "Class 12 PCB",
    "Class 12 Commerce", "Class 12 Arts", "Class 12 (Any Stream)",
    "Diploma (Engineering)", "Bachelor's B.Tech / B.E.",
    "Bachelor's B.Sc.", "Bachelor's B.Com.", "Bachelor's B.A.",
    "Bachelor's B.Pharm.", "Bachelor's MBBS",
    "Master's M.Tech / M.E.", "Master's M.Sc.", "Master's M.A.", "Master's MBA",
]

STREAMS = [
    "Science (PCM)", "Science (PCB)", "Commerce", "Arts / Humanities",
    "Engineering (Computer Science)", "Engineering (Electrical)",
    "Engineering (Mechanical)", "Engineering (Civil)", "Engineering (Electronics)",
    "Medical / Pharmacy", "Management", "Any",
]

GOALS = [
    "Civil Services (IAS / IPS)", "Banking (PO / Clerk)",
    "Railways", "Defence / Military", "Central Govt (SSC)",
    "Engineering / PSU Job", "Teaching / Research",
    "Insurance", "Medical", "State Government",
]

CATEGORIES = ["General", "OBC", "SC", "ST", "EWS", "PwD"]

COACHING = ["Self-Study", "Online Coaching", "Offline Coaching", "Hybrid"]

STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura",
    "Uttar Pradesh", "Uttarakhand", "West Bengal",
    "Delhi", "Jammu & Kashmir", "Ladakh", "Puducherry",
]


def profile_inputs(prefix: str):
    """Returns (row1_col1, row1_col2, ...) = list of Gradio components."""
    with gr.Row():
        age = gr.Number(label="🎂 Age", value=22, minimum=14, maximum=45,
                        precision=0, scale=1)
        gender = gr.Dropdown(["Male", "Female", "Other"],
                             label="👤 Gender", value="Male", scale=1)
        category = gr.Dropdown(CATEGORIES, label="📋 Category",
                               value="General", scale=1)
        state = gr.Dropdown(STATES, label="🗺️ State", value="Uttar Pradesh", scale=2)

    with gr.Row():
        qualification = gr.Dropdown(QUALIFICATIONS, label="🎓 Qualification",
                                    value="Bachelor's B.Tech / B.E.", scale=2)
        stream = gr.Dropdown(STREAMS, label="📚 Stream",
                             value="Engineering (Computer Science)", scale=2)
        goal = gr.Dropdown(GOALS, label="🎯 Career Goal",
                           value="Engineering / PSU Job", scale=2)

    with gr.Row():
        study_hours = gr.Slider(1, 12, value=5, step=1,
                                label="⏱️ Daily Study Hours", scale=2)
        coaching = gr.Dropdown(COACHING, label="🏫 Coaching Type",
                               value="Self-Study", scale=2)
        attempts = gr.Number(label="🔄 Previous Attempts", value=0,
                             minimum=0, maximum=10, precision=0, scale=1)

    return age, gender, category, state, qualification, stream, goal, \
           study_hours, coaching, attempts


# ─────────────────────────────────────────────────────────────
# Build the Gradio App
# ─────────────────────────────────────────────────────────────
with gr.Blocks(css=CUSTOM_CSS, title="🏛️ Government Exam Finder AI",
               theme=gr.themes.Base(
                   primary_hue="blue",
                   secondary_hue="indigo",
                   neutral_hue="slate",
                   font=[gr.themes.GoogleFont("Inter"), "system-ui"],
               )) as demo:

    # ── Hero Banner ──────────────────────────────────────────
    gr.HTML("""
    <div class="hero">
      <h1 style="color:#7dd3fc;font-size:2.2rem;margin:0 0 6px;font-weight:800;letter-spacing:-0.5px;">
        🏛️ Government Exam Finder AI
      </h1>
      <p style="color:#94a3b8;font-size:1.05rem;margin:0 0 10px;">
        RAG-Based Generative AI Career Advisor · CAB204 · LPU
      </p>
      <div style="display:flex;gap:12px;justify-content:center;flex-wrap:wrap;margin-top:10px;">
        <span style="background:#1e3a5f;color:#7dd3fc;padding:4px 14px;border-radius:20px;font-size:0.82rem;border:1px solid #334155;">
          📊 20 Exam Knowledge Base
        </span>
        <span style="background:#1e3a5f;color:#86efac;padding:4px 14px;border-radius:20px;font-size:0.82rem;border:1px solid #334155;">
          🤖 Mistral-7B LLM
        </span>
        <span style="background:#1e3a5f;color:#f9a8d4;padding:4px 14px;border-radius:20px;font-size:0.82rem;border:1px solid #334155;">
          🔍 FAISS Semantic Search
        </span>
        <span style="background:#1e3a5f;color:#fcd34d;padding:4px 14px;border-radius:20px;font-size:0.82rem;border:1px solid #334155;">
          🗺️ 6-Month Roadmap
        </span>
      </div>
    </div>
    """)

    with gr.Tabs():

        # ════════════════════════════════════════════════════
        # TAB 1 — Setup / Build Index
        # ════════════════════════════════════════════════════
        with gr.Tab("⚙️ Setup"):
            gr.Markdown("""
## ⚙️ Step 1 — Build the AI Knowledge Base
Before using the app, click the button below to:
1. **Load** all 20 exam documents from the CSV dataset
2. **Embed** them using `all-MiniLM-L6-v2` (SentenceTransformer)
3. **Index** them in FAISS for fast cosine similarity search

> ⏱️ First run takes ~60 seconds (model download). Subsequent runs are instant.
""")
            with gr.Group():
                with gr.Row():
                    build_btn = gr.Button("🚀 Build Knowledge Base", variant="primary",
                                         size="lg", scale=2)
                    build_status = gr.Textbox(label="Status", interactive=False,
                                             placeholder="Click Build to start…", scale=3)

            gr.Markdown("""---
## 🔑 Step 2 — Add Your HuggingFace API Key
The LLM (Mistral-7B) runs on HuggingFace Inference API (free tier).

```
# In your .env file:
HF_API_KEY=hf_your_actual_key_here
```

Get a **FREE** key: [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

---
## 📖 About This Project
| Unit | Topic | Implementation |
|------|-------|---------------|
| I | Problem Definition | This app — AI career advisor for govt exams |
| II | Tokenization + N-grams | `text_processing.py` + NLP Analysis tab |
| III | Embeddings + Cosine Similarity | `embeddings.py` + charts |
| IV | LLM + Prompt Engineering | `utils/llm_helper.py` (Mistral + dual prompts) |
| V | RAG Pipeline | `utils/rag_pipeline.py` (Load→Embed→FAISS→Retrieve→Generate) |
| VI | Ethics | Disclaimers + zero logging + bias warnings |

**Unique Features:**
- 🔀 **Dual-Mode RAG** — Exam Finder + Roadmap mode (two different LLM prompts)
- 🔮 **Future Eligibility** — LLM identifies exams the student is *close* to qualifying for
- 📊 **Live Similarity Chart** — Cosine scores visualized after every search
""")

            build_btn.click(handle_build_index, outputs=build_status)

        # ════════════════════════════════════════════════════
        # TAB 2 — Exam Finder
        # ════════════════════════════════════════════════════
        with gr.Tab("🔍 Exam Finder"):
            gr.Markdown("""
## 🔍 Find Government Exams You Can Apply To
Fill in your profile below. The AI will:
- **Retrieve** the top 6 most relevant exams using FAISS semantic search
- **Analyze** your eligibility using the LLM (Mistral-7B)
- **Recommend** the best exam to focus on
""")
            with gr.Group():
                gr.Markdown("### 👤 Your Profile")
                (age2, gender2, category2, state2,
                 qual2, stream2, goal2,
                 hours2, coach2, attempts2) = profile_inputs("ef")

            find_btn = gr.Button("🔍 Find Matching Government Exams",
                                 variant="primary", size="lg")

            with gr.Tabs():
                with gr.Tab("📋 AI Analysis"):
                    llm_out = gr.Markdown(
                        label="AI Exam Recommendation",
                        value="*Results will appear here after you click Find Exams…*"
                    )
                with gr.Tab("📊 Similarity Chart"):
                    cosine_chart = gr.Plot(label="Cosine Similarity Scores")
                with gr.Tab("📑 Retrieved Exams Table"):
                    table_out = gr.Markdown(
                        label="Top Matched Exams",
                        value="*Click Find Exams to see the retrieved exams…*"
                    )

            gr.HTML("""
            <div style="margin-top:12px;padding:10px 16px;background:#1a1a2e;
                        border:1px solid #334155;border-radius:8px;
                        color:#94a3b8;font-size:0.82rem;">
              ⚠️ <strong>Disclaimer:</strong> This is AI-generated guidance only.
              Always verify eligibility on the official exam notification before applying.
            </div>""")

            find_btn.click(
                handle_find_exams,
                inputs=[age2, gender2, category2, state2,
                        qual2, stream2, goal2, hours2, coach2, attempts2],
                outputs=[llm_out, cosine_chart, table_out],
            )

        # ════════════════════════════════════════════════════
        # TAB 3 — Roadmap Generator
        # ════════════════════════════════════════════════════
        with gr.Tab("🗺️ Study Roadmap"):
            gr.Markdown("""
## 🗺️ Generate Your 6-Month Personalized Study Plan
Select a target exam and click Generate to get a detailed, month-by-month roadmap
with books, websites, weekly targets, and mock test strategy.
""")
            with gr.Group():
                gr.Markdown("### 👤 Your Profile")
                (age3, gender3, category3, state3,
                 qual3, stream3, goal3,
                 hours3, coach3, attempts3) = profile_inputs("rm")

            with gr.Row():
                target_exam_dd = gr.Dropdown(
                    choices=[], label="🎯 Target Exam",
                    info="Select the exam you want a roadmap for",
                    scale=3, interactive=True,
                )
                target_exam_txt = gr.Textbox(
                    label="Or type exam name",
                    placeholder="e.g. UPSC Civil Services (IAS/IPS/IFS)",
                    scale=3,
                )
                refresh_btn = gr.Button("🔄 Refresh List", scale=1, variant="secondary")

            road_btn = gr.Button("🗺️ Generate My Study Roadmap",
                                 variant="primary", size="lg")
            roadmap_out = gr.Markdown(
                label="6-Month Study Roadmap",
                value="*Your personalized roadmap will appear here…*"
            )

            gr.HTML("""
            <div style="margin-top:12px;padding:10px 16px;background:#1a1a2e;
                        border:1px solid #334155;border-radius:8px;
                        color:#94a3b8;font-size:0.82rem;">
              ⚠️ AI-generated plan only. Verify the exam syllabus on the official website.
            </div>""")

            refresh_btn.click(refresh_exam_list, outputs=target_exam_dd)

            def _roadmap_wrapper(age, gender, cat, state, qual, stream, goal,
                                  hrs, coach, att, dd_val, txt_val):
                exam = txt_val.strip() if txt_val.strip() else dd_val
                return handle_roadmap(age, gender, cat, state, qual, stream,
                                       goal, hrs, coach, att, exam)

            road_btn.click(
                _roadmap_wrapper,
                inputs=[age3, gender3, category3, state3, qual3, stream3,
                        goal3, hours3, coach3, attempts3,
                        target_exam_dd, target_exam_txt],
                outputs=roadmap_out,
            )

        # ════════════════════════════════════════════════════
        # TAB 4 — NLP Analysis (Unit II + III)
        # ════════════════════════════════════════════════════
        with gr.Tab("📈 NLP Analysis"):
            gr.Markdown("""
## 📈 NLP Analysis — Unit II + Unit III
- **Unit II:** Tokenization → Text Cleaning → Stopword Removal → N-gram Model
- **Unit III:** SentenceTransformer Embeddings → Pairwise Cosine Similarity Heatmap
""")
            with gr.Row():
                nlp_text = gr.Textbox(
                    label="📝 Input Text (leave blank to use default exam corpus)",
                    placeholder="Paste any text about government exams…",
                    lines=5, scale=4,
                )
                with gr.Column(scale=1):
                    n_slider = gr.Slider(1, 4, value=2, step=1,
                                        label="N-gram size (N)")
                    nlp_btn = gr.Button("🔬 Run NLP Analysis",
                                        variant="primary", size="lg")

            stats_md = gr.Markdown(label="📊 Text Statistics")

            with gr.Tabs():
                with gr.Tab("🔤 N-gram Chart"):
                    ngram_fig_out = gr.Plot(label="Top N-grams")
                with gr.Tab("🔥 Embedding Heatmap"):
                    heat_fig_out = gr.Plot(label="Pairwise Cosine Similarity")
                    gr.Markdown(
                        "> 💡 Build the knowledge base (Setup tab) to see the heatmap. "
                        "It shows how similar exam descriptions are in embedding space."
                    )

            nlp_btn.click(
                handle_nlp_analysis,
                inputs=[nlp_text, n_slider],
                outputs=[stats_md, ngram_fig_out, heat_fig_out],
            )

        # ════════════════════════════════════════════════════
        # TAB 5 — All Exams
        # ════════════════════════════════════════════════════
        with gr.Tab("📚 All 20 Exams"):
            gr.Markdown("""
## 📚 Complete Knowledge Base — 20 Government Exams
This is the full exam database used by the RAG pipeline.
""")
            show_all_btn = gr.Button("📋 Load All Exams", variant="primary")
            exams_df = gr.DataFrame(
                label="Government Exam Knowledge Base",
                interactive=False,
                wrap=True,
            )

            gr.Markdown("""
| # | Exam | Category |
|---|------|----------|
| 1 | UPSC Civil Services (IAS/IPS/IFS) | Civil Services |
| 2 | SSC CGL | Central Govt |
| 3 | SSC CHSL | Central Govt |
| 4 | SSC MTS | Central Govt |
| 5 | IBPS PO | Banking |
| 6 | IBPS Clerk | Banking |
| 7 | SBI PO | Banking |
| 8 | IBPS RRB | Banking |
| 9 | LIC AAO | Insurance |
| 10 | RRB NTPC | Railways |
| 11 | RRB Group D | Railways |
| 12 | NDA | Defence |
| 13 | CDS | Defence |
| 14 | CAPF AC | Paramilitary |
| 15 | GATE | Engineering/PSU |
| 16 | UGC NET | Teaching/Research |
| 17 | CTET | Teaching |
| 18 | NEET UG | Medical |
| 19 | JEE Mains | Engineering |
| 20 | State PSC/PCS | State Civil Services |
""")
            show_all_btn.click(handle_show_all_exams, outputs=exams_df)

        # ════════════════════════════════════════════════════
        # TAB 6 — About / Ethics
        # ════════════════════════════════════════════════════
        with gr.Tab("ℹ️ About"):
            gr.Markdown("""
## ℹ️ About This Project

### 🏗️ RAG Architecture
```
Student Profile Input
        │
        ▼
SentenceTransformer (all-MiniLM-L6-v2) → 384-dim embedding
        │
        ▼
FAISS IndexFlatIP ◄──── 20 Exam Knowledge Base (pre-embedded)
        │
        ▼  Top 6 matches
Mistral-7B-Instruct (HF Inference API)
        │
        ├── Mode A: Exam Finder → Eligibility report + recommendation
        └── Mode B: Roadmap    → 6-month study plan + books
```

### ⚖️ Ethics (Unit VI)

| Issue | Problem | Solution |
|-------|---------|---------|
| **Bias** | Exam data may be outdated (vacancies, age limits change) | Disclaimer: "Verify on official notification before applying" |
| **Privacy** | Students share age, category, qualification — sensitive data | Zero logging. Session-only. Privacy notice in UI |
| **Misuse** | Student might make career decisions solely on AI output | Every recommendation includes "This is AI-generated guidance, not official advice" |

### 🌟 Unique Features
1. **Dual-Mode RAG** — Same profile, two different LLM prompts: Exam Finder + Roadmap
2. **Future Eligibility Detection** — LLM identifies exams student is close to (not just current)
3. **Live Similarity Chart** — Cosine scores visualized as a bar chart after every search

### 📁 File Structure
```
Exam_Finder_AI/
├── app.py                ← This app (Unit IV + V)
├── text_processing.py    ← Unit II standalone demo
├── embeddings.py         ← Unit III standalone demo
├── requirements.txt
├── .env                  ← HF_API_KEY goes here
├── dataset/
│   └── govt_exam_dataset.csv
└── utils/
    ├── __init__.py
    ├── charts.py          ← 3 chart functions
    ├── llm_helper.py      ← Unit IV (Mistral + prompts + params)
    └── rag_pipeline.py    ← Unit V (Load→Embed→FAISS→Retrieve→Generate)
```

**CAB204 · Generative AI · Academic Task 02 · Lovely Professional University**
""")

# ─────────────────────────────────────────────────────────────
# Launch
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  🏛️  Government Exam Finder AI")
    print("  CAB204 · Gen AI · Academic Task 02 · LPU")
    print("=" * 55)
    print("\n🔑 Make sure HF_API_KEY is set in your .env file")
    print("📦 Run: pip install -r requirements.txt  (first time)")
    print("🚀 Opening at: http://localhost:7860\n")

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        inbrowser=True,
    )