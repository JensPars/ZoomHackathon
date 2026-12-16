"""Model-family differences used by many_views.py and present.py."""
from transformers import AutoProcessor, AutoTokenizer


def load(model):
    """(object with apply_chat_template and .tokenizer, vLLM extra args, frames per held view, frame timestamp text for view i)"""
    if "OneVision-2" in model or "Molmo2" in model:       # own processors; one token group per frame, so a view needs one frame only
        tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if "Molmo2" in model:
            tok.chat_template = tok.chat_template or AutoProcessor.from_pretrained(model, trust_remote_code=True).chat_template
        tok.tokenizer = tok
        return tok, dict(trust_remote_code=True), 1, lambda i: f"<{i / 2:.1f} seconds>"
    return AutoProcessor.from_pretrained(model), {}, 2, lambda i: f"<{(4 * i + 1) / 4:.1f} seconds>"
