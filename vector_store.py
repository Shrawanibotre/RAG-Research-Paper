import faiss
import numpy as np

from src.models import EmbeddedChunk


class VectorStore:

    def __init__(self, dimension: int = 384):
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks = []

    def add(self, chunks: list[EmbeddedChunk]):
        """
        Add embedded chunks to the FAISS index.
        """

        embeddings = np.array(
            [chunk.embedding for chunk in chunks],
            dtype="float32"
        )

        self.index.add(embeddings)

        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k: int = 5):
        """
        Find the top-k most similar chunks.
        """

        query_vector = np.array(
            [query_embedding],
            dtype="float32"
        )

        if self.index.ntotal == 0:
            return []

        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(
            query_vector,
            top_k
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            chunk = self.chunks[index]

            results.append(
                {
                    "chunk": chunk,
                    "score": float(score)
                }
            )

        return results