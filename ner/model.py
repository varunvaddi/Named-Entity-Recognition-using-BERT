"""Frozen BERT encoder plus a small trained sequence labeling head."""
import os

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import BertModel, BertTokenizerFast

from ner.data import LABELS, MAX_LENGTH

# Set BERT_PATH to use a local copy instead of downloading from Hugging Face.
BERT_NAME = os.environ.get("BERT_PATH", "bert-base-cased")


def load_bert(name=BERT_NAME):
    tokenizer = BertTokenizerFast.from_pretrained(name)
    bert = BertModel.from_pretrained(name, add_pooling_layer=False)
    bert.requires_grad_(False)
    return tokenizer, bert.eval()


def new_head(hidden_size=768):
    return nn.Linear(hidden_size, len(LABELS))


def save_head(head, path):
    save_file(head.state_dict(), path)


def load_head(path):
    head = new_head()
    head.load_state_dict(load_file(path))
    return head.requires_grad_(False).eval()


@torch.inference_mode()
def encode(texts, tokenizer, bert):
    """Return (token features, token character offsets) for each text."""
    batch = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    offsets = batch.pop("offset_mapping")
    hidden = bert(**batch.to(bert.device)).last_hidden_state
    lengths = batch["attention_mask"].sum(dim=1).tolist()
    return [
        (hidden[i, :n].cpu(), [tuple(o) for o in offsets[i, :n].tolist()])
        for i, n in enumerate(lengths)
    ]
