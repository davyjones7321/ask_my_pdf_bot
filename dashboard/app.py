"""
Streamlit Dashboard
====================
Dark-themed, polished UI for the RAG PDF Chatbot.
Tabs: Chat, Document Explorer, Retrieved Chunks, System Stats.
"""

import os
import sys
import time
import json

import streamlit as st
import requests
import plotly.graph_objects as go
import psutil

# API base URL
API_URL = os.getenv("API_URL", "http://localhost:8000")

# Page config
st.set_page_config(
    page_title="Ask My PDF Bot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark theme CSS
st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp {
        background-color: #0e1117;
    }

    /* Chat bubbles */
    .user-msg {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        float: right;
        clear: both;
        font-size: 0.95rem;
    }

    .bot-msg {
        background: #1e2130;
        color: #e0e0e0;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
        float: left;
        clear: both;
        border: 1px solid #2a2d3e;
        font-size: 0.95rem;
    }

    .latency-badge {
        font-size: 0.75rem;
        color: #ffd700;
        margin-top: 4px;
        clear: both;
    }

    .source-box {
        background: #161927;
        border: 1px solid #2a2d3e;
        border-radius: 8px;
        padding: 8px 12px;
        margin: 4px 0;
        font-size: 0.8rem;
        color: #a0a0b0;
    }

    /* Clear float helper */
    .clearfix::after {
        content: "";
        display: table;
        clear: both;
    }

    /* Sidebar style */
    section[data-testid="stSidebar"] {
        background-color: #0a0d14;
    }

    /* Header style */
    .main-header {
        text-align: center;
        padding: 10px 0;
        background: linear-gradient(135deg, #667eea33 0%, #764ba233 100%);
        border-radius: 12px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)


# ===== Session State Init =====
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "ingested" not in st.session_state:
    st.session_state.ingested = False
if "last_chunks" not in st.session_state:
    st.session_state.last_chunks = []
if "doc_info" not in st.session_state:
    st.session_state.doc_info = []
if "query_log" not in st.session_state:
    st.session_state.query_log = []
if "ingestion_strategy" not in st.session_state:
    st.session_state.ingestion_strategy = "semantic"


def api_call(method, endpoint, **kwargs):
    """Make API call with error handling."""
    try:
        url = f"{API_URL}{endpoint}"
        resp = getattr(requests, method)(url, timeout=120, **kwargs)
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        st.error("❌ Cannot connect to API. Start it with: `uvicorn api.main:app --port 8000`")
        return None
    except Exception as e:
        st.error(f"❌ API Error: {e}")
        return None


# ===== Sidebar =====
with st.sidebar:
    st.markdown("## 📄 Ask My PDF Bot")
    st.markdown("---")

    # File uploader
    uploaded_files = st.file_uploader(
        "Upload PDFs (up to 10 files, 200MB each)",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader"
    )

    # Chunking Strategy Selector
    chunk_strategy = st.selectbox(
        "✂️ Chunking Strategy",
        ["semantic", "basic"],
        index=0
    )

    # Ingest button
    if uploaded_files:
        if st.button("🚀 Ingest Documents", use_container_width=True, type="primary"):
            with st.spinner("Processing documents..."):
                progress = st.progress(0)
                files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploaded_files]
                data = {"chunk_strategy": chunk_strategy}
                progress.progress(30)

                result = api_call("post", "/upload", files=files, data=data)
                progress.progress(100)

                if result:
                    st.session_state.ingested = True
                    st.session_state.ingestion_strategy = chunk_strategy
                    st.success(
                        f"✅ Ingested {result['num_docs']} doc(s), "
                        f"{result['num_chunks']} chunks in {result['processing_time']}s"
                    )

                    # Refresh doc info
                    doc_result = api_call("get", "/documents")
                    if doc_result:
                        st.session_state.doc_info = doc_result.get("documents", [])

    st.markdown("---")

    # Model selector
    model_choice = st.selectbox(
        "🤖 LLM Backend",
        ["gemini", "groq", "huggingface", "ollama"],
        index=0
    )

    # Top-K slider
    top_k = st.slider("🔍 Top-K Chunks", min_value=3, max_value=10, value=5)

    # HyDE toggle
    use_hyde = st.toggle("🧪 HyDE (Improved Recall)", value=False)

    st.markdown("---")

    # System monitor
    st.markdown("### 📊 System Monitor")
    try:
        cpu = psutil.cpu_percent(interval=0.3)
        mem = psutil.virtual_memory()
        col1, col2 = st.columns(2)
        with col1:
            st.metric("CPU", f"{cpu}%")
        with col2:
            st.metric("RAM", f"{mem.percent}%")
        st.progress(cpu / 100, text=f"CPU: {cpu}%")
        st.progress(mem.percent / 100, text=f"RAM: {mem.percent}%")
    except Exception:
        st.info("System stats unavailable")

    st.markdown("---")

    # Clear button
    if st.button("🗑️ Clear All", use_container_width=True):
        api_call("delete", "/reset")
        st.session_state.chat_history = []
        st.session_state.ingested = False
        st.session_state.last_chunks = []
        st.session_state.doc_info = []
        st.session_state.query_log = []
        st.rerun()


# ===== Main Area =====
st.markdown('<div class="main-header"><h1>📄 Ask My PDF Bot</h1><p style="color:#a0a0b0">Upload PDFs and ask questions — powered by RAG</p></div>', unsafe_allow_html=True)

# Tabs
tab_chat, tab_docs, tab_chunks, tab_stats = st.tabs([
    "💬 Chat", "📚 Documents", "🔎 Retrieved Chunks", "📈 System Stats"
])


# ===== Tab 1: Chat =====
with tab_chat:
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="clearfix"><div class="user-msg">{msg["content"]}</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="clearfix"><div class="bot-msg">{msg["content"]}</div></div>', unsafe_allow_html=True)

                # Latency
                if "latency" in msg:
                    st.markdown(f'<div class="latency-badge">⚡ {msg["latency"]}ms | 📦 {msg.get("chunks_used", "?")} chunks | 🤖 {msg.get("model", "?")}</div>', unsafe_allow_html=True)

                # Sources (collapsible)
                if msg.get("sources"):
                    with st.expander("📄 Sources"):
                        for src in msg["sources"]:
                            st.markdown(f'<div class="source-box">📄 {src["doc_name"]} — Page {src["page_num"]}</div>', unsafe_allow_html=True)

    strategy_changed = (st.session_state.ingested and chunk_strategy != st.session_state.ingestion_strategy)

    if strategy_changed:
        st.warning("You changed the chunking strategy. Please re-upload your documents to apply the new strategy.")

    # Chat input
    question = st.chat_input("Ask a question about your documents...", disabled=strategy_changed)

    if question:
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": question})

        # Show typing indicator
        with st.spinner("Thinking..."):
            result = api_call("post", "/query", json={
                "question": question,
                "model_choice": model_choice,
                "top_k": top_k,
                "use_hyde": use_hyde
            })

        if result:
            bot_msg = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "latency": result.get("latency_ms", 0),
                "chunks_used": result.get("chunks_used", 0),
                "model": result.get("model_used", "unknown")
            }
            st.session_state.chat_history.append(bot_msg)
            st.session_state.query_log.append({
                "question": question,
                "latency": result.get("latency_ms", 0)
            })

            # Store retrieved chunks for the chunks tab
            st.session_state.last_chunks = result.get("retrieved_chunks", [])

        st.rerun()


# ===== Tab 2: Document Explorer =====
with tab_docs:
    st.markdown("### 📚 Ingested Documents")

    if st.session_state.doc_info:
        # Summary metrics
        total_docs = len(st.session_state.doc_info)
        total_pages = sum(d.get("pages", 0) for d in st.session_state.doc_info)
        total_chunks = sum(d.get("chunks", 0) for d in st.session_state.doc_info)

        col1, col2, col3 = st.columns(3)
        col1.metric("Documents", total_docs)
        col2.metric("Total Pages", total_pages)
        col3.metric("Total Chunks", total_chunks)

        st.markdown("---")

        # Document table
        for doc in st.session_state.doc_info:
            with st.expander(f"📄 {doc['doc_name']} — {doc.get('pages', '?')} pages, {doc.get('chunks', '?')} chunks"):
                st.json(doc)
    else:
        st.info("No documents ingested yet. Upload PDFs using the sidebar.")


# ===== Tab 3: Retrieved Chunks =====
with tab_chunks:
    st.markdown("### 🔎 Last Query — Retrieved Chunks")

    if st.session_state.last_chunks:
        for i, chunk in enumerate(st.session_state.last_chunks, 1):
            score = chunk.get("score", 0)
            doc = chunk.get("doc_name", "?")
            page = chunk.get("page_num", "?")

            with st.expander(f"Chunk {i} — Score: {score:.4f} | {doc}, Page {page}"):
                st.markdown(f"**Source:** {doc}, Page {page}")
                st.markdown(f"**Relevance Score:** `{score:.6f}`")
                st.markdown("---")
                st.text(chunk.get("text", ""))
    else:
        st.info("No retrieved chunks yet. Ask a question in the Chat tab.")


# ===== Tab 4: System Stats =====
with tab_stats:
    st.markdown("### 📈 System Performance")

    # Live gauges
    col1, col2 = st.columns(2)

    try:
        cpu = psutil.cpu_percent(interval=0.5)
        mem = psutil.virtual_memory()

        with col1:
            fig_cpu = go.Figure(go.Indicator(
                mode="gauge+number",
                value=cpu,
                title={"text": "CPU Usage (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#667eea"},
                    "bgcolor": "#1e2130",
                    "steps": [
                        {"range": [0, 50], "color": "#1a3a2a"},
                        {"range": [50, 80], "color": "#3a3a1a"},
                        {"range": [80, 100], "color": "#3a1a1a"},
                    ],
                }
            ))
            fig_cpu.update_layout(
                paper_bgcolor="#0e1117",
                font_color="#e0e0e0",
                height=280
            )
            st.plotly_chart(fig_cpu, use_container_width=True)

        with col2:
            fig_ram = go.Figure(go.Indicator(
                mode="gauge+number",
                value=mem.percent,
                title={"text": "RAM Usage (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#764ba2"},
                    "bgcolor": "#1e2130",
                    "steps": [
                        {"range": [0, 50], "color": "#1a3a2a"},
                        {"range": [50, 80], "color": "#3a3a1a"},
                        {"range": [80, 100], "color": "#3a1a1a"},
                    ],
                }
            ))
            fig_ram.update_layout(
                paper_bgcolor="#0e1117",
                font_color="#e0e0e0",
                height=280
            )
            st.plotly_chart(fig_ram, use_container_width=True)
    except Exception:
        st.info("System stats unavailable")

    st.markdown("---")

    # Query stats
    st.markdown("### 📊 Query Statistics")
    if st.session_state.query_log:
        latencies = [q["latency"] for q in st.session_state.query_log]
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Queries", len(latencies))
        col2.metric("Avg Latency", f"{sum(latencies)/len(latencies):.0f}ms")
        col3.metric("Last Latency", f"{latencies[-1]:.0f}ms")

        # Latency trend
        fig_lat = go.Figure()
        fig_lat.add_trace(go.Scatter(
            y=latencies,
            mode="lines+markers",
            name="Latency (ms)",
            line=dict(color="#667eea", width=2),
            marker=dict(size=6)
        ))
        fig_lat.update_layout(
            title="Query Latency Trend",
            yaxis_title="Latency (ms)",
            xaxis_title="Query #",
            paper_bgcolor="#0e1117",
            plot_bgcolor="#1e2130",
            font_color="#e0e0e0",
            height=300
        )
        st.plotly_chart(fig_lat, use_container_width=True)
    else:
        st.info("No queries yet. Ask a question to see stats.")
