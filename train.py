"""Fine-tune BERT on the annotated texts, then evaluate it.

    python train.py                   # writes the model and metrics.json to model/

A GPU is used when there is one. On a 4-core CPU this takes about 15 minutes.
"""
import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch.nn.utils import clip_grad_norm_
from transformers import get_linear_schedule_with_warmup

from ner.data import ENTITY_TYPES, LABELS, SEED, iob_labels, load_annotations, split_annotations
from ner.model import load_base, predict_labels, save_trained, tokenize
from ner.predict import first_tag, group_words, majority_vote, merge_entities


def make_batches(annotations, batch_size):
    """Shuffle, but group texts of similar length so batches need little padding."""
    order = torch.randperm(len(annotations)).tolist()
    pool = batch_size * 50
    batches = []
    for i in range(0, len(order), pool):
        chunk = sorted(order[i : i + pool], key=lambda j: len(annotations[j][0]))
        batches += [chunk[k : k + batch_size] for k in range(0, len(chunk), batch_size)]
    return [[annotations[j] for j in batches[b]] for b in torch.randperm(len(batches))]


def fine_tune(annotations, tokenizer, model, epochs, batch_size=16, lr=4e-5, head_lr=1e-3):
    optimizer = torch.optim.AdamW(
        [
            {"params": model.bert.parameters(), "lr": lr},
            {"params": model.classifier.parameters(), "lr": head_lr},
        ],
        weight_decay=0.01,
    )
    steps = epochs * -(-len(annotations) // batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, min(50, steps // 10), steps)
    for epoch in range(epochs):
        model.train()
        batches = make_batches(annotations, batch_size)
        total = 0
        for i, batch in enumerate(batches, start=1):
            inputs, offsets = tokenize([text for text, _ in batch], tokenizer)
            labels = torch.full_like(inputs["input_ids"], -100)
            for row, token_offsets, (_, spans) in zip(labels, offsets, batch):
                row[: len(token_offsets)] = torch.tensor(iob_labels(token_offsets, spans))
            loss = model(**inputs.to(model.device), labels=labels.to(model.device)).loss
            loss.backward()
            clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
            if i % 50 == 0 or i == len(batches):
                print(f"Epoch {epoch + 1}, batch {i}/{len(batches)}, loss {total / i:.4f}", flush=True)
    return model.eval()


def entity_scores(true, predicted):
    """Precision, recall and F1 for exact matches of (start, end, type) sets, one per text."""
    scores = {}
    for name in ENTITY_TYPES + ["all"]:
        t = [{e for e in entities if name in ("all", e[2])} for entities in true]
        p = [{e for e in entities if name in ("all", e[2])} for entities in predicted]
        correct = sum(len(a & b) for a, b in zip(t, p))
        support, found = sum(map(len, t)), sum(map(len, p))
        scores[name] = {
            "precision": correct / found if found else 0,
            "recall": correct / support if support else 0,
            "f1": 2 * correct / (support + found) if support + found else 0,
            "support": support,
        }
    return scores


def evaluate(annotations, tokenizer, model, batch_size=32):
    """Score exact entities, IOB tags per token, and entity types per word."""
    predictions = []
    for i in range(0, len(annotations), batch_size):
        texts = [text for text, _ in annotations[i : i + batch_size]]
        predictions += predict_labels(texts, tokenizer, model)

    true_entities, found_entities, true_tags, found_tags = [], [], [], []
    words = {"majority": ([], []), "first_tag": ([], [])}
    for (text, spans), (tokens, offsets, label_ids) in zip(annotations, predictions):
        gold_ids = iob_labels(offsets, spans)
        found = merge_entities(text, group_words(tokens, offsets, label_ids))
        true_entities.append(set(spans))
        found_entities.append({(e.start, e.end, e.entity_type) for e in found})
        true_tags += gold_ids
        found_tags += label_ids
        for name, reconcile in (("majority", majority_vote), ("first_tag", first_tag)):
            for collected, ids in zip(words[name], (gold_ids, label_ids)):
                collected += [w.entity_type for w in group_words(tokens, offsets, ids, reconcile)]

    names = ["O"] + ENTITY_TYPES
    return {
        "entities": entity_scores(true_entities, found_entities),
        "tokens": tag_report(true_tags, found_tags, list(range(len(LABELS))), LABELS),
        "words_majority": tag_report(*words["majority"], names, names),
        "words_first_tag": tag_report(*words["first_tag"], names, names),
    }


def tag_report(true, predicted, labels, names):
    return classification_report(
        true, predicted, labels=labels, target_names=names, zero_division=0, output_dict=True
    )


def print_summary(name, metrics):
    print(f"\n{name}: exact entity matches")
    for entity_type, s in metrics["entities"].items():
        print(
            f"{entity_type:>8}  precision {s['precision']:.2f}  recall {s['recall']:.2f}"
            f"  F1 {s['f1']:.2f}  ({s['support']} entities)"
        )
    for level in ("tokens", "words_majority", "words_first_tag"):
        r = metrics[level]
        print(f"{level}: accuracy {r['accuracy']:.2f}, macro F1 {r['macro avg']['f1-score']:.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="assignment5_data.json")
    parser.add_argument("--output", type=Path, default=Path("model"))
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    train, val, test = split_annotations(load_annotations(args.data))
    print(f"{len(train)} training, {len(val)} validation, {len(test)} test texts", flush=True)
    tokenizer, model = load_base()
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    fine_tune(train, tokenizer, model, args.epochs)
    save_trained(tokenizer, model, args.output)

    metrics = {}
    for name, annotations in (("validation", val), ("test", test)):
        metrics[name] = evaluate(annotations, tokenizer, model)
        print_summary(name.capitalize(), metrics[name])
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
