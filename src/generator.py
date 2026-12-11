"""Load the generator LLM once and answer questions from a context. Owner: Jayesh."""

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"


def generate(question: str, context: str, max_new_tokens: int = 64) -> str:
    """Greedy decoding (do_sample=False), same prompt template for every experiment."""
    raise NotImplementedError
