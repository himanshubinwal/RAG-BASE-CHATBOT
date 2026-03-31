import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind – PDF Chat",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

/* ---- Global ---- */
html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
}

/* Background */
.stApp {
    background: #0a0a0f;
    color: #e8e6f0;
}

/* ---- Sidebar ---- */
[data-testid="stSidebar"] {
    background: #0f0f1a !important;
    border-right: 1px solid #1e1e35;
}
[data-testid="stSidebar"] * { color: #c9c6d8 !important; }

/* ---- Headings ---- */
h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
    letter-spacing: -0.02em;
}

/* Hero title */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(135deg, #a78bfa 0%, #60a5fa 50%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
    margin-bottom: 0.2rem;
}
.hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #5a5a7a;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* ---- Chat bubbles ---- */
.chat-wrap { display: flex; flex-direction: column; gap: 1rem; }

.bubble-user {
    align-self: flex-end;
    background: linear-gradient(135deg, #6d28d9, #4f46e5);
    color: #f0eeff;
    border-radius: 18px 18px 4px 18px;
    padding: 0.75rem 1.1rem;
    max-width: 72%;
    font-size: 0.88rem;
    box-shadow: 0 4px 20px rgba(109,40,217,0.3);
}

.bubble-ai {
    align-self: flex-start;
    background: #13131f;
    border: 1px solid #252540;
    color: #d4d0e8;
    border-radius: 18px 18px 18px 4px;
    padding: 0.75rem 1.1rem;
    max-width: 78%;
    font-size: 0.88rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}

.bubble-label {
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
    opacity: 0.5;
}

/* ---- Status badge ── */
.status-badge {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    font-weight: 500;
    margin-bottom: 1rem;
}
.status-ready   { background: #052e16; color: #4ade80; border: 1px solid #166534; }
.status-pending { background: #1c1207; color: #fbbf24; border: 1px solid #92400e; }

/* ---- File uploader ---- */
[data-testid="stFileUploader"] {
    background: #0f0f1a;
    border: 1px dashed #2a2a45;
    border-radius: 12px;
    padding: 0.5rem;
}

/* ---- Input box ---- */
.stTextInput input, .stChatInput textarea {
    background: #0f0f1a !important;
    border: 1px solid #252540 !important;
    border-radius: 10px !important;
    color: #e8e6f0 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.88rem !important;
}

/* ---- Buttons ---- */
.stButton > button {
    background: linear-gradient(135deg, #6d28d9, #4f46e5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    letter-spacing: 0.03em !important;
    padding: 0.5rem 1.5rem !important;
    transition: opacity 0.2s ease !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ---- Divider ---- */
hr { border-color: #1e1e35 !important; }

/* ---- Metric cards ---- */
[data-testid="stMetric"] {
    background: #0f0f1a;
    border: 1px solid #1e1e35;
    border-radius: 12px;
    padding: 0.8rem 1rem;
}
[data-testid="stMetricLabel"] { color: #5a5a7a !important; font-size: 0.7rem !important; }
[data-testid="stMetricValue"] { color: #a78bfa !important; font-family: 'Syne', sans-serif !important; }

/* ---- Scrollable chat area ---- */
.chat-scroll {
    max-height: 58vh;
    overflow-y: auto;
    padding-right: 0.5rem;
    scrollbar-width: thin;
    scrollbar-color: #252540 transparent;
}

/* ---- Spinner tweak ---- */
.stSpinner > div { border-top-color: #a78bfa !important; }
</style>
""", unsafe_allow_html=True)


# ── Session state defaults ────────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []          # list of {"role": "user"|"ai", "text": str}
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "doc_meta" not in st.session_state:
    st.session_state.doc_meta = {}              # {"name": ..., "pages": ..., "chunks": ...}


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vectorstore(pdf_bytes: bytes, file_name: str):
    """Save uploaded PDF to a temp file, chunk it, embed and return a Chroma vectorstore."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name

    loader = PyMuPDFLoader(tmp_path)
    docs = loader.load()
    os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    embed = get_embedding_model()
    vs = Chroma.from_documents(documents=chunks, embedding=embed)

    return vs, {"name": file_name, "pages": len(docs), "chunks": len(chunks)}


def ask_rag(query: str, vectorstore) -> str:
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    retrieved = retriever.invoke(query)
    context = "\n\n".join([d.page_content for d in retrieved])

    llm = ChatMistralAI(model="mistral-small-2506")
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful AI assistant. Use the provided context to answer. "
         "If the answer isn't in the context, say so clearly."),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ])

    response = llm.invoke(prompt.invoke({"context": context, "question": query}))
    return response.content


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 DocMind")
    st.markdown("---")

    st.markdown("### Upload PDF")
    uploaded = st.file_uploader(
        "Drop your PDF here",
        type=["pdf"],
        label_visibility="collapsed",
    )

    if uploaded:
        if st.button("⚡ Process PDF", use_container_width=True):
            with st.spinner("Embedding document…"):
                vs, meta = build_vectorstore(uploaded.read(), uploaded.name)
                st.session_state.vectorstore = vs
                st.session_state.doc_meta = meta
                st.session_state.chat_history = []  # fresh chat for new doc
            st.success("Ready to chat!")

    st.markdown("---")

    if st.session_state.vectorstore:
        meta = st.session_state.doc_meta
        st.markdown(
            f'<span class="status-badge status-ready">● READY</span>',
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        col1.metric("Pages", meta.get("pages", "—"))
        col2.metric("Chunks", meta.get("chunks", "—"))
        st.caption(f"📄 {meta.get('name', '')}")
    else:
        st.markdown(
            '<span class="status-badge status-pending">○ NO DOCUMENT</span>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    if st.button("🗑 Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")
    st.caption("Powered by MistralAI · LangChain · Chroma")


# ── Main panel ────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">DocMind</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Retrieval-Augmented PDF Intelligence</div>', unsafe_allow_html=True)

# Chat history display
chat_placeholder = st.empty()

def render_chat():
    bubbles_html = '<div class="chat-scroll"><div class="chat-wrap">'
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            bubbles_html += f"""
            <div class="bubble-user">
                <div class="bubble-label">You</div>
                {msg["text"]}
            </div>"""
        else:
            bubbles_html += f"""
            <div class="bubble-ai">
                <div class="bubble-label">AI</div>
                {msg["text"]}
            </div>"""
    bubbles_html += "</div></div>"
    chat_placeholder.markdown(bubbles_html, unsafe_allow_html=True)

render_chat()

# ── Input bar ─────────────────────────────────────────────────────────────────
if not st.session_state.vectorstore:
    st.info("👈 Upload and process a PDF from the sidebar to start chatting.")
else:
    user_input = st.chat_input("Ask anything about your document…")
    if user_input and user_input.strip():
        st.session_state.chat_history.append({"role": "user", "text": user_input})
        render_chat()

        with st.spinner("Thinking…"):
            answer = ask_rag(user_input, st.session_state.vectorstore)

        st.session_state.chat_history.append({"role": "ai", "text": answer})
        render_chat()
        st.rerun()