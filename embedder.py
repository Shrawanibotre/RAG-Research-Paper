from sentence_transformers import SentenceTransformer
from src.models import Chunk, EmbeddedChunk


class Embedder:

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        embedded_chunks = []
        for chunk in chunks:
            embedding = self.model.encode(
                chunk.text,
                normalize_embeddings=True
            )
            embedded_chunk = EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                paper_name=chunk.paper_name,
                start_page=chunk.start_page,
                end_page=chunk.end_page,
                text=chunk.text,
                embedding=embedding.tolist()
            )
            embedded_chunks.append(embedded_chunk)
        return embedded_chunks

    def embed_query(self, query: str):
        return self.model.encode(query, normalize_embeddings=True)