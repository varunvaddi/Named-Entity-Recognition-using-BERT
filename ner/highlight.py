"""Render entities as colored HTML highlights."""
from html import escape

# entity type: (background color, plain-language name)
STYLES = {
    "PERSON": ("#ffd166", "Person"),
    "NORP": ("#d9b8ff", "Nationality, religion or politics"),
    "ORG": ("#9ecbff", "Organization"),
    "GPE": ("#9be7b0", "Country, city or state"),
    "LOC": ("#7fdede", "Other location"),
    "DATE": ("#ffb59e", "Date"),
    "MONEY": ("#ffaad4", "Money"),
}

CSS = """<style>
.tweet { font-size: 1.25rem; line-height: 2.3; white-space: pre-wrap; overflow-wrap: anywhere; }
.entity { color: #1a1a1a; border-radius: 0.35em; padding: 0.2em 0.4em;
  -webkit-box-decoration-break: clone; box-decoration-break: clone; }
.entity small { font-size: 0.6em; font-weight: 700; margin-left: 0.5em; }
.legend { display: flex; flex-wrap: wrap; gap: 0.5rem; font-size: 0.85rem; }
</style>"""


def highlight(text, entities):
    parts, position = [], 0
    for entity in entities:
        color = STYLES[entity.entity_type][0]
        parts.append(escape(text[position : entity.start]))
        parts.append(
            f'<mark class="entity" style="background:{color}">{escape(entity.text)}'
            f"<small>{entity.entity_type}</small></mark>"
        )
        position = entity.end
    parts.append(escape(text[position:]))
    return f'{CSS}<div class="tweet">{"".join(parts)}</div>'


def legend():
    items = "".join(
        f'<span class="entity" style="background:{color}">{name}<small>{entity_type}</small></span>'
        for entity_type, (color, name) in STYLES.items()
    )
    return f'{CSS}<div class="legend">{items}</div>'
