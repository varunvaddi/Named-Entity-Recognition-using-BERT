from ner.data import LABEL2ID, LABELS, iob_labels, trim_spans
from ner.highlight import highlight
from ner.predict import Entity, first_tag, group_words, majority_vote, merge_entities
from train import entity_scores


def ids(*labels):
    return [LABEL2ID[label] for label in labels]


def test_label_order_matches_notebook():
    assert LABELS[:5] == ["O", "B-PERSON", "I-PERSON", "B-NORP", "I-NORP"]
    assert len(LABELS) == 15


def test_iob_labels():
    offsets = [(0, 0), (0, 3), (4, 10), (11, 15), (0, 0)]  # [CLS] Air France says [SEP]
    assert iob_labels(offsets, [(0, 10, "ORG")]) == ids("O", "B-ORG", "I-ORG", "O", "O")


def test_trim_spans():
    text = "in Paris , on Monday"
    spans = [(2, 9, "GPE"), (8, 9, "ORG"), (14, 20, "DATE")]
    assert trim_spans(text, spans) == [(3, 8, "GPE"), (14, 20, "DATE")]


def test_reconcile_strategies():
    tokens = ["Z", "##uck", "##er"]
    offsets = [(0, 1), (1, 4), (4, 6)]
    labels = ids("B-ORG", "I-PERSON", "I-PERSON")
    assert group_words(tokens, offsets, labels, majority_vote)[0].entity_type == "PERSON"
    assert group_words(tokens, offsets, labels, first_tag)[0].entity_type == "ORG"


def entities(text, tokens, offsets, labels):
    found = merge_entities(text, group_words(tokens, offsets, labels))
    return [(e.text, e.entity_type) for e in found]


def test_merges_words_and_keeps_original_text():
    assert entities(
        "Air  France says", ["Air", "France", "says"], [(0, 3), (5, 11), (12, 16)],
        ids("B-ORG", "I-ORG", "O"),
    ) == [("Air  France", "ORG")]


def test_neighbouring_types_stay_separate():
    assert entities(
        "German Angela", ["German", "Angela"], [(0, 6), (7, 13)], ids("B-NORP", "B-PERSON")
    ) == [("German", "NORP"), ("Angela", "PERSON")]


def test_same_type_separated_by_other_word_is_two_entities():
    assert entities(
        "Paris , Rome", ["Paris", ",", "Rome"], [(0, 5), (6, 7), (8, 12)],
        ids("B-GPE", "O", "I-GPE"),
    ) == [("Paris", "GPE"), ("Rome", "GPE")]


def test_highlight_escapes_html_and_keeps_line_breaks():
    text = "<b>hi</b>\nParis"
    html = highlight(text, [Entity(10, 15, "GPE", "Paris")])
    assert "<b>" not in html
    assert "&lt;b&gt;hi&lt;/b&gt;\n<mark" in html
    assert ">Paris<" in html


def test_exact_match_scores():
    true = [{(0, 5, "GPE"), (6, 12, "DATE")}, set()]
    predicted = [{(0, 5, "GPE"), (6, 10, "DATE")}, {(0, 3, "ORG")}]
    scores = entity_scores(true, predicted)
    assert scores["GPE"]["f1"] == 1
    assert scores["ORG"] == {"precision": 0, "recall": 0, "f1": 0, "support": 0}
    assert scores["all"] == {"precision": 1 / 3, "recall": 1 / 2, "f1": 0.4, "support": 2}
