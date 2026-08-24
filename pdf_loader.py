import pdfplumber
from pathlib import Path

from src.models import DocumentPage


class PDFLoader:

    def __init__(self, pdf_path: str):
        self.pdf_path = Path(pdf_path)

    def load(self) -> list[DocumentPage]:

        pages = []

        with pdfplumber.open(self.pdf_path) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()

                if text:
                    pages.append(
                        DocumentPage(
                            paper_name=self.pdf_path.stem,
                            page_number=page_number,
                            text=text
                        )
                    )

        return pages