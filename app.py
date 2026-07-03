import streamlit as st
from rag import (
    extract_text,
    chunk_text,
    get_embeddings,
    store_in_chroma,
    retrieve_top_k,
    generate_answer,
)

# ---------------- UI CONFIG ----------------
st.set_page_config(
    page_title="Simple RAG Demo",
    page_icon="🧠",
    layout="wide"
)

# ---------------- HEADER ----------------
st.markdown(
    """
    <h1 style='text-align: center; color: #4CAF50;'>
        🧠 Simple RAG — Beginner Friendly
    </h1>
    <p style='text-align: center; color: gray;'>
        Upload a document → Ask questions → Get AI answers using Ollama + ChromaDB
    </p>
    <hr>
    """,
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("⚙️ Controls")
    st.info("1. Upload TXT\n2. Process Document\n3. Ask Questions")
    st.markdown("---")
    st.caption("Built with Streamlit + Ollama + ChromaDB")

# ---------------- SESSION STATE ----------------
if "chunks" not in st.session_state:
    st.session_state["chunks"] = []

if "processed" not in st.session_state:
    st.session_state["processed"] = False

# ---------------- UPLOAD SECTION ----------------
st.subheader("📂 Upload Document")

uploaded_file = st.file_uploader(
    "Drop your TXT file here",
    type=["txt"]
)

if uploaded_file:
    st.success(f"File loaded: {uploaded_file.name}")

    if st.button("🚀 Process Document"):
        try:
            with st.spinner("Processing document..."):
                text = extract_text(uploaded_file)

                chunks = chunk_text(text, chunk_size=500, chunk_overlap=50)
                st.session_state["chunks"] = chunks

                st.info(f"🔹 Created {len(chunks)} chunks")

                embeddings = get_embeddings(chunks)
                store_in_chroma(chunks, embeddings)

                st.session_state["processed"] = True

            st.success("✅ Document processed successfully!")

        except Exception as e:
            st.error("❌ Error while processing document")
            st.exception(e)

# ---------------- DIVIDER ----------------
st.markdown("---")

# ---------------- CHAT SECTION ----------------
st.subheader("💬 Ask Questions")

question = st.text_input("Type your question here...")

col1, col2 = st.columns([1, 3])

with col1:
    ask_btn = st.button("🔍 Ask")

with col2:
    st.caption("Tip: Ask something related to your uploaded document")

if ask_btn:
    if not st.session_state.get("processed"):
        st.warning("⚠️ Please process a document first.")
    elif not question:
        st.warning("⚠️ Please enter a question.")
    else:
        try:
            with st.spinner("Searching relevant context..."):
                results = retrieve_top_k(question, k=3)

            st.markdown("### 📌 Retrieved Context")

            for i, doc in enumerate(results):
                with st.expander(f"Chunk {i+1}"):
                    st.write(doc.get("text", ""))

            context = "\n\n".join([r.get("text", "") for r in results])

            with st.spinner("Generating answer..."):
                answer = generate_answer(context, question)

            st.markdown("### 🤖 Final Answer")
            st.success(answer)

        except Exception as e:
            st.error("❌ Error while generating answer")
            st.exception(e)
