from pathlib import Path

from pdf_loader import PDFLoader
from chunker import Chunker
from embedder import Embedder
from vector_store import VectorStore
from prompt_builder import PromptBuilder
from llm import LLM


def ingest_documents():

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    papers_folder = PROJECT_ROOT / "data" / "papers"

    chunker = Chunker()
    embedder = Embedder()
    prompt_builder = PromptBuilder()
    llm = LLM()

    # One vector store for ALL papers
    vector_store = VectorStore(dimension=384)

    # -----------------------------
    # INGEST ALL PDFS
    # -----------------------------
    for pdf_file in papers_folder.glob("*.pdf"):

        print(f"\nProcessing: {pdf_file.name}")

        loader = PDFLoader(pdf_file)

        pages = loader.load()

        print(f"Loaded {len(pages)} pages")

        chunks = chunker.chunk(pages)

        print(f"Created {len(chunks)} chunks")

        embedded_chunks = embedder.embed(chunks)

        print(f"Created {len(embedded_chunks)} embeddings")

        vector_store.add(embedded_chunks)

        print(
            f"FAISS index contains "
            f"{vector_store.index.ntotal} vectors"
        )

    # -----------------------------
    # USER QUERY
    # -----------------------------
    query = "How does ColBERT perform passage retrieval?"

    # Create query embedding
    query_embedding = embedder.embed_query(query)

    # Retrieve top chunks
    results = vector_store.search(
        query_embedding,
        top_k=3
    )

    retrieved_chunks = [
        result["chunk"]
        for result in results
    ]

    # Build prompt
    prompt = prompt_builder.build(
        query=query,
        chunks=retrieved_chunks
    )

    print("\n========== GENERATED PROMPT ==========\n")
    print(prompt)

    # Generate answer using LLM
    answer = llm.generate(prompt)

    print("\n========== ANSWER ==========\n")
    print(answer)

    # Optional: show retrieved chunks
    print("\n========== TOP 3 RESULTS ==========")

    for result in results:

        chunk = result["chunk"]
        score = result["score"]

        print(f"\nScore: {score:.4f}")
        print(f"Paper: {chunk.paper_name}")
        print(f"Pages: {chunk.start_page}-{chunk.end_page}")
        print(f"Text:\n{chunk.text[:500]}")
        print("-" * 70)


if __name__ == "__main__":
    ingest_documents()