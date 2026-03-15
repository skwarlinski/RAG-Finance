import streamlit as st
import os
from src.rag_pipeline import RAGPipeline
from src.chat_history import ChatHistory
from src.cost_tracker import CostTracker

st.set_page_config(
    page_title="FinanceRAG",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
with open("src/style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Initialize session state
if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = ChatHistory()
if "cost_tracker" not in st.session_state:
    st.session_state.cost_tracker = CostTracker()
if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

# ── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-header"><span class="logo">📊</span><span class="logo-text">FinanceRAG</span></div>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("### 📂 Baza Wiedzy")
    uploaded_files = st.file_uploader(
        "Wgraj dokumenty finansowe (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Raporty roczne, analizy finansowe, sprawozdania"
    )

    if uploaded_files:
        if st.button("⚡ Zaindeksuj dokumenty", use_container_width=True):
            with st.spinner("Przetwarzanie dokumentów..."):
                result = st.session_state.rag.load_documents(uploaded_files)
                if result["success"]:
                    st.session_state.documents_loaded = True
                    st.success(f"✅ Zaindeksowano {result['chunks']} fragmentów z {result['files']} pliku/ów")
                else:
                    st.error(f"❌ Błąd: {result['error']}")

    st.markdown("---")

    # Cost tracker display
    st.markdown("### 💰 Monitoring Kosztów")
    costs = st.session_state.cost_tracker.get_summary()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Zapytania", costs["total_queries"])
        st.metric("Tokeny IN", f"{costs['total_input_tokens']:,}")
    with col2:
        st.metric("Koszt łączny", f"${costs['total_cost']:.4f}")
        st.metric("Tokeny OUT", f"{costs['total_output_tokens']:,}")

    if costs["total_queries"] > 0:
        st.caption(f"Śr. koszt/zapytanie: ${costs['avg_cost_per_query']:.4f}")

    st.markdown("---")

    # Chat controls
    st.markdown("### ⚙️ Ustawienia")
    model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"], index=0)
    top_k = st.slider("Fragmenty kontekstu", 1, 8, 3, help="Ile fragmentów dokumentu dołączyć do odpowiedzi")

    if st.button("🗑️ Wyczyść historię", use_container_width=True):
        st.session_state.chat_history.clear()
        st.session_state.cost_tracker.reset()
        st.rerun()

# ── MAIN AREA ────────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-title">Finance<span class="accent">RAG</span></h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Inteligentny asystent do analizy dokumentów finansowych</p>', unsafe_allow_html=True)

if not st.session_state.documents_loaded:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">📄</div>
        <h3>Wgraj dokumenty finansowe</h3>
        <p>Załaduj raporty roczne, analizy lub sprawozdania finansowe w formacie PDF.<br>
        Następnie zadawaj pytania w języku naturalnym.</p>
        <div class="feature-grid">
            <div class="feature-card">🔍 <strong>Wyszukiwanie semantyczne</strong><br>Odpowiedzi bazujące na Twoich dokumentach</div>
            <div class="feature-card">💬 <strong>Historia rozmów</strong><br>Kontekst zachowany przez całą sesję</div>
            <div class="feature-card">📊 <strong>Monitoring kosztów</strong><br>Śledzenie tokenów i wydatków API</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    # Chat messages display
    messages = st.session_state.chat_history.get_messages()

    if not messages:
        st.markdown("""
        <div class="chat-hint">
            <strong>💡 Przykładowe pytania:</strong><br>
            „Jaki był przychód netto w ostatnim roku?"&nbsp;&nbsp;|&nbsp;&nbsp;
            „Porównaj EBITDA rok do roku"&nbsp;&nbsp;|&nbsp;&nbsp;
            „Jakie są główne ryzyka biznesowe?"
        </div>
        """, unsafe_allow_html=True)

    for msg in messages:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "📊"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "sources" in msg:
                with st.expander("📎 Źródła"):
                    for src in msg["sources"]:
                        st.caption(f"📄 **{src['file']}** — strona {src.get('page', '?')} | fragment: _{src['snippet']}_")

    # Chat input
    if prompt := st.chat_input("Zadaj pytanie o dokumenty finansowe..."):
        st.session_state.chat_history.add_message("user", prompt)

        with st.chat_message("user", avatar="🧑"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="📊"):
            with st.spinner("Analizuję dokumenty..."):
                response = st.session_state.rag.query(
                    question=prompt,
                    chat_history=st.session_state.chat_history.get_messages()[:-1],
                    model=model,
                    top_k=top_k
                )

            st.markdown(response["answer"])

            # Track costs
            st.session_state.cost_tracker.add_query(
                input_tokens=response["usage"]["input_tokens"],
                output_tokens=response["usage"]["output_tokens"],
                model=model
            )

            # Sources
            if response.get("sources"):
                with st.expander("📎 Źródła"):
                    for src in response["sources"]:
                        st.caption(f"📄 **{src['file']}** — strona {src.get('page', '?')} | fragment: _{src['snippet']}_")

            st.session_state.chat_history.add_message(
                "assistant",
                response["answer"],
                sources=response.get("sources", [])
            )
            st.rerun()
