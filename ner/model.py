"""BERT with a token classification head, fine-tuned for entity recognition."""
import os
from pathlib import Path

import torch
from transformers import BertForTokenClassification, BertTokenizerFast

from ner.data import LABEL2ID, LABELS, MAX_LENGTH

# The weights are too large for the repository, so they are stored in a GitHub release.
MODEL_DIR = Path(__file__).parent.parent / "model"
WEIGHTS_URL = (
    "https://github.com/varunvaddi/Named-Entity-Recognition-using-BERT"
    "/releases/download/model-v1/model.safetensors"
)
WEIGHTS_SHA256 = "1755d94e9cc25f9f07c9469f9111a9b3e1d729c0f893ec286027874ff060720a"

# Set BERT_PATH to train from a local copy instead of downloading from Hugging Face.
BASE_MODEL = os.environ.get("BERT_PATH", "bert-base-cased")


def load_base():
    """Return the pretrained tokenizer and BERT with a new, untrained head."""
    tokenizer = BertTokenizerFast.from_pretrained(BASE_MODEL)
    model = BertForTokenClassification.from_pretrained(
        BASE_MODEL, id2label=dict(enumerate(LABELS)), label2id=LABEL2ID
    )
    return tokenizer, model


def save_trained(tokenizer, model, directory):
    """Save in half precision, which halves the download."""
    tokenizer.save_pretrained(directory)
    model.half().save_pretrained(directory)
    model.float()


def load_trained(directory=MODEL_DIR):
    """Load the fine-tuned model, downloading its weights the first time."""
    weights = Path(directory) / "model.safetensors"
    if not weights.exists():
        torch.hub.download_url_to_file(
            WEIGHTS_URL, str(weights), hash_prefix=WEIGHTS_SHA256, progress=False
        )
    tokenizer = BertTokenizerFast.from_pretrained(directory)
    model = BertForTokenClassification.from_pretrained(directory, dtype=torch.float32)
    return tokenizer, model.eval()


def tokenize(texts, tokenizer):
    """Return (model inputs, one list of (start, end) character offsets per text)."""
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    lengths = batch["attention_mask"].sum(dim=1).tolist()
    offsets = [
        [tuple(offset) for offset in row[:length]]
        for row, length in zip(batch.pop("offset_mapping").tolist(), lengths)
    ]
    return batch, offsets


@torch.inference_mode()
def predict_labels(texts, tokenizer, model):
    """Return (tokens, offsets, label ids) for each text."""
    batch, offsets = tokenize(texts, tokenizer)
    predicted = model(**batch.to(model.device)).logits.argmax(dim=-1).tolist()
    return [
        (tokenizer.convert_ids_to_tokens(ids[: len(o)]), o, labels[: len(o)])
        for ids, o, labels in zip(batch["input_ids"].tolist(), offsets, predicted)
    ]
