"""Train the sequence labeling head on frozen BERT features, then evaluate it.

    python train.py                   # writes model/head.safetensors and model/metrics.json

BERT is frozen, so its output for each tweet is computed once and reused in every epoch.
"""
import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch import nn

from ner.data import ENTITY_TYPES, LABELS, SEED, iob_labels, load_annotations, split_annotations
from ner.model import encode, load_bert, new_head, save_head
from ner.predict import first_tag, group_words, majority_vote


def build_features(annotations, tokenizer, bert, batch_size=32):
    """Return one (features, label ids, tokens, offsets) tuple per tweet, in order."""
    order = sorted(range(len(annotations)), key=lambda i: len(annotations[i][0]))
    examples = [None] * len(annotations)
    for i in range(0, len(order), batch_size):
        batch = order[i : i + batch_size]
        encoded = encode([annotations[j][0] for j in batch], tokenizer, bert)
        for j, (features, offsets) in zip(batch, encoded):
            text, info = annotations[j]
            tokens = tokenizer(text, truncation=True, max_length=len(offsets)).tokens()
            labels = torch.tensor(iob_labels(offsets, info["entities"]))
            examples[j] = (features.clone(), labels, tokens, offsets)
    return examples


def train_head(examples, epochs, batch_size=16, lr=5e-5, weight_decay=0.01, dropout=0.2):
    torch.manual_seed(SEED)
    head = new_head(examples[0][0].shape[1])
    drop = nn.Dropout(dropout)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        losses = []
        for batch in torch.randperm(len(examples)).split(batch_size):
            features = torch.cat([examples[i][0] for i in batch])
            labels = torch.cat([examples[i][1] for i in batch])
            loss = loss_function(head(drop(features)), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch + 1}/{epochs}, loss {sum(losses) / len(losses):.4f}", flush=True)
    return head.eval()


@torch.inference_mode()
def evaluate_tokens(head, examples):
    """Per-token IOB scores, the notebook's validation report."""
    true = torch.cat([e[1] for e in examples]).tolist()
    predicted = torch.cat([head(e[0]).argmax(dim=-1) for e in examples]).tolist()
    return report(true, predicted, list(range(len(LABELS))), LABELS)


@torch.inference_mode()
def evaluate_words(head, examples, reconcile):
    """Per-word entity type scores after merging word pieces, the notebook's test report.

    Unlike the notebook, [CLS] and [SEP] are left out, so 'O' support is smaller.
    """
    true, predicted = [], []
    for features, labels, tokens, offsets in examples:
        label_ids = head(features).argmax(dim=-1).tolist()
        true += [w.entity_type for w in group_words(tokens, offsets, labels.tolist(), reconcile)]
        predicted += [w.entity_type for w in group_words(tokens, offsets, label_ids, reconcile)]
    names = ["O"] + ENTITY_TYPES
    return report(true, predicted, names, names)


def report(true, predicted, labels, names):
    kwargs = dict(labels=labels, target_names=names, zero_division=0)
    print(classification_report(true, predicted, **kwargs))
    return classification_report(true, predicted, output_dict=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="assignment5_data.json")
    parser.add_argument("--output", type=Path, default=Path("model"))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    tokenizer, bert = load_bert()
    bert.to("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test = split_annotations(load_annotations(args.data))
    print(f"{len(train)} training, {len(val)} validation, {len(test)} test tweets", flush=True)

    head = train_head(build_features(train, tokenizer, bert), args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)
    save_head(head, args.output / "head.safetensors")

    print("\nValidation, per token")
    metrics = {"validation_tokens": evaluate_tokens(head, build_features(val, tokenizer, bert))}
    test_examples = build_features(test, tokenizer, bert)
    print("\nTest, per word, majority voting")
    metrics["test_words_majority"] = evaluate_words(head, test_examples, majority_vote)
    print("\nTest, per word, first tag")
    metrics["test_words_first_tag"] = evaluate_words(head, test_examples, first_tag)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
