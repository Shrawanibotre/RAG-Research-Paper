from src.models import Chunk


class PromptBuilder:

    def build(
        self,
        query: str,
        chunks: list[Chunk]
    ) -> str:
        """
        Build a prompt using the user's question
        and retrieved document chunks.
        """

        context_parts = []

        for i, chunk in enumerate(chunks, start=1):

            context_parts.append(
                f"""[Source {i}]
Paper: {chunk.paper_name}
Pages: {chunk.start_page}-{chunk.end_page}

{chunk.text}
"""
            )

        context = "\n".join(context_parts)

        prompt = f"""You are a research assistant helping answer questions about research papers.

Use ONLY the provided context to answer the question.

If the context does not contain enough information, say that you do not have enough information.

When possible, mention the paper and page that support your answer.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

        return prompt