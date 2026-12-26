"""Load the annotated texts and convert character spans to IOB token labels."""
import json

from sklearn.model_selection import train_test_split

ENTITY_TYPES = ["PERSON", "NORP", "ORG", "GPE", "LOC", "DATE", "MONEY"]
LABELS = ["O"] + [f"{prefix}-{t}" for t in ENTITY_TYPES for prefix in ("B", "I")]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}
MAX_LENGTH = 128
SEED = 21


def load_annotations(path):
    """Return (text, [(start, end, type), ...]) pairs with trimmed spans."""
    with open(path, encoding="utf-8") as f:
        annotations = json.load(f)["annotations"]
    return [(text, trim_spans(text, info["entities"])) for text, info in annotations]


def trim_spans(text, spans):
    """Drop spaces at the edges of annotated spans, and spans that are only spaces.

    A leading space would otherwise make the entity's first token I- instead of B-.
    """
    trimmed = []
    for start, end, entity_type in spans:
        span = text[start:end]
        if span.strip():
            start += len(span) - len(span.lstrip())
            trimmed.append((start, start + len(span.strip()), entity_type))
    return trimmed


def split_annotations(annotations):
    """64/16/20 train/validation/test split, with the notebook's random_state."""
    train, test = train_test_split(annotations, test_size=0.2, random_state=SEED)
    train, val = train_test_split(train, test_size=0.2, random_state=SEED)
    return train, val, test


def iob_labels(offsets, spans):
    """Label each token from (start, end, type) character spans, longest span first."""
    labels = ["O"] * len(offsets)
    for start, end, entity_type in sorted(spans, key=lambda s: s[1] - s[0], reverse=True):
        for i, (token_start, token_end) in enumerate(offsets):
            overlaps = token_start < end and token_end > start
            if overlaps and labels[i] == "O":
                prefix = "B" if token_start == start else "I"
                labels[i] = f"{prefix}-{entity_type}"
    return [LABEL2ID[label] for label in labels]
