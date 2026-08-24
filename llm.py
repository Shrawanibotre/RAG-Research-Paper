from ollama import Client


class LLM:
    """
    Handles communication with Ollama.
    """

    def __init__(
        self,
        model_name: str = "mistral"
    ):
        self.model_name = model_name
        self.client = Client(base_url="http://localhost:11434")

    def generate(
        self,
        prompt: str
    ) -> str:
        """
        Send prompt to Ollama and return answer text.
        """

        response = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            stream=False
        )

        return response["response"]