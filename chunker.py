from src.models import Chunk, DocumentPage


class Chunker:
    """
    Converts DocumentPage objects into Chunk objects.
    """

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, pages: list[DocumentPage]) -> list[Chunk]:
        """
        Split pages into overlapping word-based chunks.
        """

        chunks = []
        chunk_id = 1

        for page in pages:

            words = page.text.split()

            start = 0

            while start < len(words):

                end = start + self.chunk_size

                chunk_words = words[start:end]

                chunk_text = " ".join(chunk_words)

                chunk = Chunk(
                    chunk_id=f"{page.paper_name}_{chunk_id}",
                    paper_name=page.paper_name,
                    start_page=page.page_number,
                    end_page=page.page_number,
                    text=chunk_text
                )

                chunks.append(chunk)

                chunk_id += 1

                start += self.chunk_size - self.overlap

        return chunks