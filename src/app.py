import streamlit as st
import streamlit.components.v1 as components
from rag_chat import (
    ask_question,
    ask_pdf_question,
    recommend_papers,
    summarize_paper,
    compare_papers,
    generate_related_questions
)
from pdf_ingest import process_uploaded_pdf

PAGE_ICON = """
<svg width="96" height="96" viewBox="0 0 96 96" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="96" height="96" rx="22" fill="#E0E7FF"/>
  <rect x="22" y="16" width="38" height="48" rx="8" fill="#C7D2FE"/>
  <rect x="28" y="26" width="22" height="3" rx="1.5" fill="#4338CA"/>
  <rect x="28" y="33" width="16" height="3" rx="1.5" fill="#4338CA"/>
  <rect x="28" y="40" width="19" height="3" rx="1.5" fill="#4338CA"/>
  <rect x="28" y="47" width="13" height="3" rx="1.5" fill="#4338CA"/>
  <circle cx="62" cy="56" r="18" fill="#C4B5FD"/>
  <circle cx="62" cy="56" r="11" fill="#EDE9FE"/>
  <circle cx="62" cy="56" r="5" fill="#6366F1"/>
  <rect x="73" y="66" width="14" height="5" rx="2.5" fill="#4F46E5" transform="rotate(45 73 66)"/>
</svg>
"""

st.set_page_config(
    page_title="AI Research Assistant for ArXiv Papers",
    page_icon=PAGE_ICON,
    layout="wide"
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "questions_asked" not in st.session_state:
    st.session_state.questions_asked = 0
if "sources_retrieved" not in st.session_state:
    st.session_state.sources_retrieved = 0
if "pdf_chunks" not in st.session_state:
    st.session_state.pdf_chunks = None
if "pdf_embeddings" not in st.session_state:
    st.session_state.pdf_embeddings = None
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "knowledge_mode" not in st.session_state:
    st.session_state.knowledge_mode = "arxiv"

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:10px 0 20px;">
        <svg width="60" height="60" viewBox="0 0 96 96" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="96" height="96" rx="22" fill="#E0E7FF"/>
            <rect x="22" y="16" width="38" height="48" rx="8" fill="#C7D2FE"/>
            <rect x="28" y="26" width="22" height="3" rx="1.5" fill="#4338CA"/>
            <rect x="28" y="33" width="16" height="3" rx="1.5" fill="#4338CA"/>
            <rect x="28" y="40" width="19" height="3" rx="1.5" fill="#4338CA"/>
            <rect x="28" y="47" width="13" height="3" rx="1.5" fill="#4338CA"/>
            <circle cx="62" cy="56" r="18" fill="#C4B5FD"/>
            <circle cx="62" cy="56" r="11" fill="#EDE9FE"/>
            <circle cx="62" cy="56" r="5" fill="#6366F1"/>
            <rect x="73" y="66" width="14" height="5" rx="2.5" fill="#4F46E5" transform="rotate(45 73 66)"/>
        </svg>
        <div style="font-size:15px; font-weight:800; color:#312E81; margin-top:10px; line-height:1.3;">
            Powered by RAG + LLaMA 3.3 70B
        </div>
        <div style="font-size:12px; color:#475569; margin-top:6px;">
            Ask, retrieve, compare, summarize.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='border:none; border-top:1.5px solid #C7D2FE; margin:0 0 16px;'>", unsafe_allow_html=True)

    if st.button("🗑️ Clear Chat", use_container_width=True, type="secondary"):
        st.session_state.messages = []
        st.session_state.questions_asked = 0
        st.session_state.sources_retrieved = 0
        st.rerun()

    show_context_toggle = st.toggle("Show retrieved chunks", value=True)

    st.markdown("<hr style='border:none; border-top:1.5px solid #C7D2FE; margin:16px 0;'>", unsafe_allow_html=True)

    # Feature: PDF upload & chat.
    # Lets a user upload their own PDF, which is extracted, chunked, and
    # embedded in memory for the session — no persistent storage — then
    # used as an alternate knowledge source for the chat below.
    st.markdown("""
    <div style="font-size:11px; font-weight:800; color:#312E81;
                margin-bottom:10px; letter-spacing:0.08em;">
        📄 CHAT WITH YOUR OWN PDF
    </div>
    """, unsafe_allow_html=True)

    uploaded_pdf = st.file_uploader(
        "Upload a PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    if uploaded_pdf is not None and uploaded_pdf.name != st.session_state.pdf_name:
        with st.spinner("Extracting text and building embeddings..."):
            chunks, embeddings = process_uploaded_pdf(uploaded_pdf)

        if chunks:
            st.session_state.pdf_chunks = chunks
            st.session_state.pdf_embeddings = embeddings
            st.session_state.pdf_name = uploaded_pdf.name
            st.session_state.knowledge_mode = "pdf"
            st.success(f"✅ Processed {len(chunks)} chunks from **{uploaded_pdf.name}**")
        else:
            st.error("Couldn't extract any text from that PDF (it may be scanned/image-only).")

    if st.session_state.pdf_chunks:
        st.caption(f"📎 Ready: {st.session_state.pdf_name} ({len(st.session_state.pdf_chunks)} chunks)")

        if st.button("Remove PDF", use_container_width=True):
            st.session_state.pdf_chunks = None
            st.session_state.pdf_embeddings = None
            st.session_state.pdf_name = None
            st.session_state.knowledge_mode = "arxiv"
            st.rerun()

        st.session_state.knowledge_mode = st.radio(
            "Ask questions about:",
            options=["arxiv", "pdf"],
            format_func=lambda m: "📚 ArXiv Corpus" if m == "arxiv" else "📄 My Uploaded PDF",
            index=0 if st.session_state.knowledge_mode == "arxiv" else 1,
            label_visibility="visible"
        )
    else:
        st.session_state.knowledge_mode = "arxiv"

    st.markdown("<hr style='border:none; border-top:1.5px solid #C7D2FE; margin:16px 0;'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:11px; font-weight:800; color:#312E81;
                margin-bottom:10px; letter-spacing:0.08em;">
        📊 SESSION STATS
    </div>
    """, unsafe_allow_html=True)

    stats_col1, stats_col2 = st.columns(2)

    with stats_col1:
        st.markdown(f"""
        <div style="background:#E0E7FF; border-radius:12px; padding:10px 8px; text-align:center;">
            <div style="font-size:22px; font-weight:800; color:#312E81;">{st.session_state.questions_asked}</div>
            <div style="font-size:10px; color:#4338CA; font-weight:600;">Questions</div>
        </div>
        """, unsafe_allow_html=True)

    with stats_col2:
        st.markdown(f"""
        <div style="background:#E0E7FF; border-radius:12px; padding:10px 8px; text-align:center;">
            <div style="font-size:22px; font-weight:800; color:#312E81;">{st.session_state.sources_retrieved}</div>
            <div style="font-size:10px; color:#4338CA; font-weight:600;">Sources</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border:none; border-top:1.5px solid #C7D2FE; margin:16px 0;'>", unsafe_allow_html=True)

    st.markdown("""
    <div style="font-size:11px; font-weight:800; color:#312E81;
                margin-bottom:12px; letter-spacing:0.08em;">
        📈 RAGAS EVALUATION
    </div>
    """, unsafe_allow_html=True)

    ragas_scores = [
        ("Faithfulness", 0.6429),
        ("Answer Relevancy", 0.7237),
        ("Context Precision", 0.6000),
        ("Context Recall", 0.5333),
    ]

    for metric, score in ragas_scores:
        bar_pct = int(score * 100)

        if score >= 0.70:
            bar_color = "#6366F1"
            badge_bg = "#E0E7FF"
            badge_fg = "#312E81"
            badge_txt = "Good"
        elif score >= 0.55:
            bar_color = "#ca8a04"
            badge_bg = "#fef9c3"
            badge_fg = "#854d0e"
            badge_txt = "Fair"
        else:
            bar_color = "#dc2626"
            badge_bg = "#fee2e2"
            badge_fg = "#991b1b"
            badge_txt = "Low"

        st.markdown(f"""
        <div style="margin-bottom:13px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:5px;">
                <span style="font-size:11.5px; color:#312E81; font-weight:700;">{metric}</span>
                <span style="background:{badge_bg}; color:{badge_fg}; font-size:10px;
                             font-weight:700; padding:2px 7px; border-radius:999px;">
                    {badge_txt} · {score:.2f}
                </span>
            </div>
            <div style="background:#E0E7FF; border-radius:999px; height:6px; overflow:hidden;">
                <div style="width:{bar_pct}%; background:{bar_color};
                            border-radius:999px; height:6px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border:none; border-top:1.5px solid #C7D2FE; margin:16px 0;'>", unsafe_allow_html=True)

    with st.expander("⚙️ Tech Stack"):
        tech_groups = [
            ("Frontend", ["Streamlit"]),
            ("Backend", ["Python", "FastAPI"]),
            ("Vector Database", ["ChromaDB"]),
            ("Embeddings", ["Sentence Transformers"]),
            ("LLM", ["Groq LLaMA 3.3 70B"]),
            ("Evaluation", ["RAGAS"]),
            ("Deployment", ["Docker"]),
        ]

        for group_name, items in tech_groups:
            pills_html = "".join([
                f'<span style="background:#E0E7FF; color:#312E81; font-size:10.5px; font-weight:700; '
                f'padding:3px 9px; border-radius:999px; margin:2px 2px 2px 0; display:inline-block;">{item}</span>'
                for item in items
            ])

            st.markdown(f"""
            <div style="margin-bottom:8px;">
                <div style="font-size:10px; color:#4338CA; font-weight:600;
                            letter-spacing:0.05em; margin-bottom:4px;">{group_name.upper()}</div>
                {pills_html}
            </div>
            """, unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; font-size:11px; color:#4338CA;
                padding:12px 0 4px; line-height:1.8;">
        <span style="color:#312E81; font-weight:700;">ArXiv AI Research Assistant</span><br>
        Built with RAG + LLM
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F5F3FF;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

section[data-testid="stSidebar"] {
    background: #EEF2FF;
    border-right: 1.5px solid #C7D2FE;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1rem;
}

section[data-testid="stSidebar"] .stButton > button {
    background: #E0E7FF !important;
    color: #312E81 !important;
    border: 1.5px solid #C7D2FE !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 13px !important;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background: #C7D2FE !important;
}

.paper-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-left: 5px solid #6366F1;
    border-radius: 18px;
    padding: 16px;
    margin: 12px 0 8px 0;
    box-shadow: 0 4px 12px rgba(99,102,241,0.07);
}

.source-rank {
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 6px;
}

.source-title {
    color: #111827;
    font-size: 15px;
    font-weight: 800;
    line-height: 1.45;
}

.context-card {
    background: #F5F3FF;
    border: 1px solid #C7D2FE;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 10px;
    color: #1F2937;
}

.context-card b {
    color: #1F2937;
}

.related-card {
    background: #F5F3FF;
    border: 1px solid #C7D2FE;
    border-left: 4px solid #6366F1;
    border-radius: 14px;
    padding: 12px;
    margin-bottom: 8px;
    font-weight: 600;
    color: #111827;
}

div[data-testid="stChatInput"] > div {
    border-color: #C7D2FE !important;
    border-radius: 16px !important;
    box-shadow: 0 2px 8px rgba(99,102,241,0.08) !important;
    background: #ffffff !important;
}

div[data-testid="stChatInput"] > div:focus-within {
    border-color: #6366F1 !important;
    box-shadow: 0 0 0 3px #E0E7FF !important;
}

div[data-testid="stChatInput"] button {
    background-color: #E0E7FF !important;
    border-radius: 10px !important;
    border: none !important;
}

div[data-testid="stChatInput"] button:hover {
    background-color: #C4B5FD !important;
}

div[data-testid="stExpander"] summary p {
    font-weight: 700 !important;
    font-size: 1rem !important;
    color: #111827 !important;
}

.stButton > button {
    border-radius: 999px !important;
    border: 1.5px solid #C7D2FE !important;
    background: #E0E7FF !important;
    color: #312E81 !important;
    font-weight: 600 !important;
    font-size: 13px !important;
}

.stButton > button:hover {
    background: #C7D2FE !important;
    border-color: #6366F1 !important;
    color: #312E81 !important;
}

.footer {
    text-align: center;
    color: #64748b;
    margin-top: 30px;
}
</style>
""", unsafe_allow_html=True)

components.html("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;700;800&display=swap');
  * { font-family: 'DM Sans', sans-serif; }
</style>
<div style="background:#ffffff; border-radius:24px; padding:30px;
            border: 1.5px solid #C7D2FE;
            box-shadow: 0 8px 24px rgba(99,102,241,0.08);">
    <div style="display:flex; align-items:center; gap:15px;">
        <svg width="58" height="58" viewBox="0 0 96 96" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect width="96" height="96" rx="22" fill="#E0E7FF"/>
            <rect x="22" y="16" width="38" height="48" rx="8" fill="#C7D2FE"/>
            <rect x="28" y="26" width="22" height="3" rx="1.5" fill="#4338CA"/>
            <rect x="28" y="33" width="16" height="3" rx="1.5" fill="#4338CA"/>
            <rect x="28" y="40" width="19" height="3" rx="1.5" fill="#4338CA"/>
            <rect x="28" y="47" width="13" height="3" rx="1.5" fill="#4338CA"/>
            <circle cx="62" cy="56" r="18" fill="#C4B5FD"/>
            <circle cx="62" cy="56" r="11" fill="#EDE9FE"/>
            <circle cx="62" cy="56" r="5" fill="#6366F1"/>
            <rect x="73" y="66" width="14" height="5" rx="2.5" fill="#4F46E5" transform="rotate(45 73 66)"/>
        </svg>
        <div>
            <div style="font-size:12px; color:#6366F1; font-weight:700; letter-spacing:0.08em;">
                Using Retrieval Augmented Generation System
            </div>
            <div style="font-size:32px; font-weight:900; color:#312E81; line-height:1.2;">
                AI Research Assistant for ArXiv Papers
            </div>
        </div>
    </div>
    <div style="margin-top:14px; color:#475569; font-size:15px; line-height:1.6;">
        Ask questions, retrieve relevant AI/ML papers, generate grounded answers,
        summarize sources, compare papers, and inspect retrieved context.
    </div>
    <div style="margin-top:16px; display:flex; flex-wrap:wrap; gap:10px;">
        <span style="background:#E0E7FF; color:#4F46E5; padding:6px 13px; border-radius:999px; font-size:13px; font-weight:700; border:1px solid #C7D2FE;">RAG</span>
        <span style="background:#E0E7FF; color:#4F46E5; padding:6px 13px; border-radius:999px; font-size:13px; font-weight:700; border:1px solid #C7D2FE;">ChromaDB</span>
        <span style="background:#E0E7FF; color:#4F46E5; padding:6px 13px; border-radius:999px; font-size:13px; font-weight:700; border:1px solid #C7D2FE;">Sentence Transformers</span>
        <span style="background:#E0E7FF; color:#4F46E5; padding:6px 13px; border-radius:999px; font-size:13px; font-weight:700; border:1px solid #C7D2FE;">Groq LLM</span>
        <span style="background:#E0E7FF; color:#4F46E5; padding:6px 13px; border-radius:999px; font-size:13px; font-weight:700; border:1px solid #C7D2FE;">Summarization</span>
        <span style="background:#E0E7FF; color:#4F46E5; padding:6px 13px; border-radius:999px; font-size:13px; font-weight:700; border:1px solid #C7D2FE;">Paper Comparison</span>
    </div>
</div>
""", height=240)

components.html("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;700;800&display=swap');
  * { font-family: 'DM Sans', sans-serif; }
</style>
<div style="display:grid; grid-template-columns:repeat(3,1fr); gap:16px;
            margin-top:20px;">
    <div style="background:#ffffff; padding:20px; border-radius:16px;
                border:1.5px solid #C7D2FE;
                box-shadow: 0 4px 12px rgba(99,102,241,0.06);">
        <svg width="36" height="36" viewBox="0 0 24 24" fill="none">
            <circle cx="11" cy="11" r="7" stroke="#4338CA" stroke-width="2" stroke-linecap="round"/>
            <path d="M16.5 16.5 L21 21" stroke="#4338CA" stroke-width="2.2" stroke-linecap="round"/>
            <path d="M8 11 h6 M11 8 v6" stroke="#4338CA" stroke-width="1.8" stroke-linecap="round"/>
        </svg>
        <div style="font-weight:800; color:#312E81; margin-top:10px; font-size:15px;">Semantic Search</div>
        <div style="color:#4338CA; margin-top:6px; font-size:13px; line-height:1.5;">Finds relevant chunks using embeddings.</div>
    </div>

    <div style="background:#ffffff; padding:20px; border-radius:16px;
                border:1.5px solid #C7D2FE;
                box-shadow: 0 4px 12px rgba(99,102,241,0.06);">
        <svg width="36" height="36" viewBox="0 0 24 24" fill="none">
            <rect x="3" y="3" width="10" height="13" rx="2" fill="#C4B5FD"/>
            <rect x="9" y="9" width="12" height="12" rx="2" fill="#6366F1" opacity="0.85"/>
            <path d="M12 14 l2.5 2.5 L19 12" stroke="white" stroke-width="2"
                  stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
        <div style="font-weight:800; color:#312E81; margin-top:10px; font-size:15px;">Grounded Answers</div>
        <div style="color:#4338CA; margin-top:6px; font-size:13px; line-height:1.5;">Answers based on retrieved context.</div>
    </div>

    <div style="background:#ffffff; padding:20px; border-radius:16px;
                border:1.5px solid #C7D2FE;
                box-shadow: 0 4px 12px rgba(99,102,241,0.06);">
        <svg width="36" height="36" viewBox="0 0 24 24" fill="none">
            <rect x="3" y="4" width="8" height="11" rx="2" fill="#C7D2FE"/>
            <rect x="7" y="7" width="8" height="11" rx="2" fill="#C4B5FD"/>
            <rect x="11" y="10" width="8" height="11" rx="2" fill="#6366F1"/>
            <path d="M13 14 h4 M13 17 h3" stroke="white" stroke-width="1.4" stroke-linecap="round"/>
        </svg>
        <div style="font-weight:800; color:#312E81; margin-top:10px; font-size:15px;">Paper Tools</div>
        <div style="color:#4338CA; margin-top:6px; font-size:13px; line-height:1.5;">Summarize and compare papers.</div>
    </div>
</div>
""", height=180)

st.markdown("### 💡 Try example questions")

example_questions = [
    "What are transformers?",
    "Compare transformers vs RNNs",
    "Explain attention mechanism in simple terms",
    "What are hallucinations in LLMs?"
]

cols = st.columns(2)

for i, q in enumerate(example_questions):
    with cols[i % 2]:
        if st.button(q, key=f"example_question_{i}", use_container_width=True):
            st.session_state.example_query = q

query = st.chat_input("Ask a research question...")

if "example_query" in st.session_state:
    query = st.session_state.example_query
    del st.session_state.example_query

USER_AVATAR = "https://api.dicebear.com/7.x/thumbs/svg?seed=user&backgroundColor=C7D2FE&shapeColor=4338CA"
ASSISTANT_AVATAR = "https://api.dicebear.com/7.x/bottts-neutral/svg?seed=arxiv&backgroundColor=ede9fe"

for msg in st.session_state.messages:
    avatar = USER_AVATAR if msg["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.write(msg["content"])

ICON_CONFIDENCE = """<svg width="22" height="22" viewBox="0 0 24 24" fill="none"
  style="vertical-align:middle; margin-right:8px;">
  <rect x="3" y="14" width="3" height="7" rx="1.5" fill="#6366F1" opacity="0.35"/>
  <rect x="8" y="10" width="3" height="11" rx="1.5" fill="#6366F1" opacity="0.55"/>
  <rect x="13" y="6" width="3" height="15" rx="1.5" fill="#6366F1" opacity="0.75"/>
  <rect x="18" y="2" width="3" height="19" rx="1.5" fill="#6366F1"/>
</svg>"""

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.questions_asked += 1

    with st.chat_message("user", avatar=USER_AVATAR):
        st.write(query)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        # Feature: PDF upload & chat.
        # When a PDF has been uploaded and selected as the active knowledge
        # source, answer strictly from that document instead of the arXiv
        # corpus.
        pdf_mode = (
            st.session_state.knowledge_mode == "pdf"
            and st.session_state.pdf_chunks is not None
        )

        if pdf_mode:
            with st.spinner(f"Searching {st.session_state.pdf_name}..."):
                answer, context_docs, score = ask_pdf_question(
                    query,
                    st.session_state.pdf_chunks,
                    st.session_state.pdf_embeddings,
                    st.session_state.pdf_name
                )
                sources = []
        else:
            with st.spinner("Searching papers..."):
                answer, sources, score, context_docs = ask_question(query)

        st.session_state.sources_retrieved += len(sources)

        st.markdown(
            "<div style='font-size:1.15rem;font-weight:700;color:#111827;margin-bottom:4px;'>Answer</div>",
            unsafe_allow_html=True
        )

        if pdf_mode:
            st.caption(f"📄 Answered from **{st.session_state.pdf_name}**")

        st.write(answer)

        if not pdf_mode:
            related_questions = generate_related_questions(query, answer)

            if related_questions:
                with st.expander("💡 Related Questions"):
                    for rq in related_questions:
                        st.markdown(
                            f"<div class='related-card'>{rq}</div>",
                            unsafe_allow_html=True
                        )

        st.markdown(
            f"<div style='display:flex;align-items:center;margin-top:16px;margin-bottom:4px;'>"
            f"{ICON_CONFIDENCE}"
            f"<span style='font-size:1.15rem;font-weight:700;color:#111827;'>Confidence</span></div>",
            unsafe_allow_html=True
        )

        st.progress(min(score, 1.0))
        st.write(round(score, 3))

        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:
            st.metric("Confidence", round(score, 3))
        with metric_col2:
            st.metric("Matched Chunks" if pdf_mode else "Sources Found", len(context_docs) if pdf_mode else len(sources))
        with metric_col3:
            st.metric("Context Chunks", len(context_docs))

        if not pdf_mode:
            if sources:
                with st.expander("Sources", icon=":material/article:"):
                    for i, s in enumerate(sources[:5]):
                        title = s.get("title", "Untitled Paper")
                        pdf_url = s.get("pdf_url", "")
                        relevance = s.get("relevance_score", 0)

                        if relevance >= 0.7:
                            relevance_color = "#15803d"
                            relevance_label = "High"
                        elif relevance >= 0.4:
                            relevance_color = "#ca8a04"
                            relevance_label = "Medium"
                        else:
                            relevance_color = "#64748b"
                            relevance_label = "Low"

                        st.markdown(f"""
                        <div class='paper-card'>
                            <div class='source-rank' style='color:{relevance_color};'>
                                Source {i + 1} &nbsp;•&nbsp; Relevance: {relevance} ({relevance_label})
                            </div>
                            <div class='source-title'>{title}</div>
                        </div>
                        """, unsafe_allow_html=True)

                        col1, col2, col3 = st.columns([1.2, 1.3, 5])

                        with col1:
                            if pdf_url:
                                st.link_button("Open Paper", pdf_url)

                        with col2:
                            if st.button("Summarize", key=f"summarize_{i}_{title}"):
                                with st.spinner("Summarizing..."):
                                    st.info(summarize_paper(title, pdf_url))

                    if len(sources) > 5:
                        st.caption(f"Showing top 5 of {len(sources)} retrieved sources.")

                    if len(sources) >= 2:
                        st.divider()
                        if st.button("Compare Top 2 Papers"):
                            with st.spinner("Comparing top papers..."):
                                st.success(compare_papers(sources[0], sources[1]))

                # Feature: Research paper recommendation engine.
                # Suggests additional related papers beyond the ones already
                # shown as primary sources, based on the question + answer.
                exclude_titles = [s.get("title", "") for s in sources[:5]]
                recommendations = recommend_papers(query, answer, exclude_titles, top_n=3)

                if recommendations:
                    with st.expander("📚 Recommended Papers", expanded=True):
                        for rec in recommendations:
                            rec_title = rec.get("title", "Untitled Paper")
                            rec_url = rec.get("pdf_url", "")

                            title_html = (
                                f'<a href="{rec_url}" target="_blank" '
                                f'style="color:#111827; text-decoration:none;">{rec_title}</a>'
                                if rec_url else rec_title
                            )

                            st.markdown(
                                f"<div class='related-card'>{title_html}</div>",
                                unsafe_allow_html=True
                            )
            else:
                st.info("No strong relevant sources found for this question.")

        if show_context_toggle:
            with st.expander("🔎 Retrieved Context"):
                if not context_docs:
                    st.write("No clean retrieved context available.")
                else:
                    for i, c in enumerate(context_docs[:3]):
                        text = c.get("text", "")[:400]
                        title = st.session_state.pdf_name if pdf_mode else c.get("title", "Untitled Paper")

                        st.markdown(f"""
                        <div class='context-card'>
                            <b>Chunk {i + 1}</b><br>
                            <b>{"Document" if pdf_mode else "Paper"}:</b> {title}<br><br>
                            {text}...
                        </div>
                        """, unsafe_allow_html=True)

        st.session_state.messages.append({"role": "assistant", "content": answer})

st.markdown("<div class='footer'>About this project: RAG-powered assistant for searching, answering, summarizing, comparing, and evaluating ArXiv AI/ML papers.</div>", unsafe_allow_html=True)