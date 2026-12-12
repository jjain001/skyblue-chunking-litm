"""Answer a question from a context with Qwen2.5-3B-Instruct (greedy)."""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# Loaded once at import, not on every call
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
)
model.eval()

# Same instruction wording as the Lost in the Middle paper
INSTRUCTION = ("Write a high-quality answer for the given question "
               "using only the provided search results.")


def generate(question, context, max_new_tokens=64):
    if context:
        user = f"{INSTRUCTION}\n\n{context}\n\nQuestion: {question}\nAnswer:"
    else:  # closed-book: no documents
        user = f"Question: {question}\nAnswer:"
    msgs = [{"role": "user", "content": user}]

    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tok.eos_token_id)

    new_tokens = out[0][inputs["input_ids"].shape[1]:]   # drop the echoed prompt
    return tok.decode(new_tokens, skip_special_tokens=True).strip()
