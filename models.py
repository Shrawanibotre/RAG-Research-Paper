from dataclasses import dataclass


@dataclass
class DocumentPage:
    """Single page extracted from a PDF."""
    paper_name: str
    page_number: int
    text: str


@dataclass
class Chunk:
    """A chunk of text from a document."""
    chunk_id: str
    paper_name: str
    start_page: int
    end_page: int
    text: str


@dataclass
class EmbeddedChunk:
    """A chunk with its embedding vector."""
    chunk_id: str
    paper_name: str
    start_page: int
    end_page: int
    text: str
    embedding: list