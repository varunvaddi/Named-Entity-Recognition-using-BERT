"""Turn token predictions into word tags and highlighted entity spans."""
from collections import Counter
from dataclasses import dataclass
from itertools import groupby

from ner.data import LABELS
from ner.model import encode


@dataclass
class Word:
    start: int
    end: int
    entity_type: str  # "O" or an entity type


@dataclass
class Entity:
    start: int
    end: int
    entity_type: str
    text: str


def majority_vote(types):
    """Most common tag; a tie goes to the tag that appears first."""
    return Counter(types).most_common(1)[0][0]


def first_tag(types):
    return types[0]


def group_words(tokens, offsets, label_ids, reconcile=majority_vote):
    """Merge '##' word pieces into words and give each word one entity type."""
    groups = []
    for token, (start, end), label_id in zip(tokens, offsets, label_ids):
        if start == end:  # [CLS] and [SEP]
            continue
        if token.startswith("##") and groups:
            groups[-1].append((start, end, LABELS[label_id]))
        else:
            groups.append([(start, end, LABELS[label_id])])
    return [
        Word(
            start=group[0][0],
            end=group[-1][1],
            entity_type=reconcile([label.split("-")[-1] for _, _, label in group]),
        )
        for group in groups
    ]


def merge_entities(text, words):
    """Join neighbouring words that share an entity type."""
    entities = []
    for entity_type, run in groupby(words, key=lambda word: word.entity_type):
        if entity_type != "O":
            run = list(run)
            start, end = run[0].start, run[-1].end
            entities.append(Entity(start, end, entity_type, text[start:end]))
    return entities


def find_entities(text, tokenizer, bert, head):
    if not text.strip():
        return []
    features, offsets = encode([text], tokenizer, bert)[0]
    label_ids = head(features).argmax(dim=-1).tolist()
    tokens = tokenizer(text, truncation=True, max_length=len(offsets)).tokens()
    return merge_entities(text, group_words(tokens, offsets, label_ids))
