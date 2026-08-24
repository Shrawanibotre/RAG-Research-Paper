import streamlit as st
import tempfile
from pathlib import Path

from src.pdf_loader import PDFLoader
from src.chunker import Chunker
from src.embedder import Embedder
from src.vector_store import VectorStore
from src.llm import LLM
from src.prompt_builder import PromptBuilder

st.set_page_config(
    page_title="Research Paper RAG",
    page_icon="📄",
    layout="wide"
)

st.title("Research Paper RAG")
st.caption("Upload research papers and ask questions based on their content.")

st.divider()


# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = VectorStore(dimension=384)

if "embedder" not in st.session_state:
    st.session_state.embedder = Embedder(model_name="all-MiniLM-L6-v2")

if "uploaded_paper_names" not in st.session_state:
    st.session_state.uploaded_paper_names = []

if "search_results" not in st.session_state:
    st.session_state.search_results = []


# File upload section
uploaded_files = st.file_uploader(
    "Upload Research Papers",
    type=["pdf"],
    accept_multiple_files=True
)

# Process newly uploaded files
if uploaded_files:

    new_files = [
        f for f in uploaded_files
        if f.name not in st.session_state.uploaded_paper_names
    ]

    if new_files:
        st.info(f"Processing {len(new_files)} new document(s)...")

        pdf_loader = PDFLoader("")
        chunker = Chunker(chunk_size=500, overlap=50)

        for uploaded_file in new_files:

            # Save uploaded file to temp location
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                tmp_path = tmp_file.name

            try:
                # Load PDF
                loader = PDFLoader(tmp_path)
                pages = loader.load()

                # Chunk pages
                chunks = chunker.chunk(pages)

                # Embed chunks
                embedded_chunks = st.session_state.embedder.embed(chunks)

                # Add to vector store
                st.session_state.vector_store.add(embedded_chunks)

                # Track uploaded file
                st.session_state.uploaded_paper_names.append(uploaded_file.name)

                st.success(f"✓ Processed {uploaded_file.name}")

            finally:
                # Clean up temp file
                Path(tmp_path).unlink()

    # Display uploaded papers
    with st.expander("Uploaded Documents", expanded=False):
        for name in st.session_state.uploaded_paper_names:
            st.write(f"📄 {name}")

    st.divider()

    # Query section
    st.subheader("Ask a Question")

    query = st.text_input(
        "Enter your question",
        placeholder="How does ColBERT perform passage retrieval?"
    )

    ask_button = st.button(
        "Ask",
        use_container_width=True
    )

    if ask_button:

        if not query.strip():
            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching documents..."):

                vector_store = st.session_state.vector_store
                embedder = st.session_state.embedder

                # Embed query
                query_embedding = embedder.embed_query(query)

                # Search vector store
                results = vector_store.search(
                    query_embedding,
                    top_k=3
                )

                st.session_state.search_results = results

                if not results:
                    st.warning("No relevant documents found.")

                else:

                    # Get retrieved chunks
                    retrieved_chunks = [
                        result["chunk"]
                        for result in results
                    ]

                    # Build prompt
                    prompt_builder = PromptBuilder()
                    prompt = prompt_builder.build(
                        query=query,
                        chunks=retrieved_chunks
                    )

                    # Generate answer
                    try:
                        llm = LLM(model_name="llama2")
                        answer = llm.generate(prompt)

                        st.subheader("Answer")
                        st.write(answer)

                    except Exception as e:
                        st.error(
                            f"Error generating answer: {str(e)}\n\n"
                            "Make sure Ollama is running locally (ollama serve) "
                            "with llama2 model installed."
                        )

    # Display sources with similarity scores
    if st.session_state.search_results:

        st.subheader("Sources")

        for i, result in enumerate(st.session_state.search_results, start=1):

            chunk = result["chunk"]
            score = result["score"]

            with st.expander(
                f"{i}. {chunk.paper_name} | Pages {chunk.start_page}-{chunk.end_page} | Similarity: {score:.3f}"
            ):
                st.write(chunk.text)

else:

    st.info("Upload PDF files to get started.")