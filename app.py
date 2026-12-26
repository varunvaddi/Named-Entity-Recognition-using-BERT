"""Paste a tweet and see its named entities highlighted.

streamlit run app.py
"""
from pathlib import Path

import streamlit as st

from ner.data import MAX_LENGTH
from ner.highlight import highlight, legend
from ner.model import load_bert, load_head
from ner.predict import find_entities

HEAD_PATH = Path(__file__).parent / "model" / "head.safetensors"
EXAMPLES = {
    "Politics": "President Barack Obama met German Chancellor Angela Merkel in Berlin on Tuesday.",
    "Travel": "Just landed in New York! Meeting with Google on Monday, then off to Paris in March.",
    "Aid": "The United Nations says $40 million in aid reached Sudan last week.",
}

st.set_page_config(page_title="Tweet entity highlighter", page_icon="🔎")


@st.cache_resource(show_spinner="Loading the model. The first start can take a minute.")
def load_model():
    return *load_bert(), load_head(HEAD_PATH)


def use_example(text):
    st.session_state.tweet = text


st.title("Tweet entity highlighter")
st.write("Paste a tweet to find the people, places, organizations, dates and money in it.")

with st.container(horizontal=True):
    for name, example in EXAMPLES.items():
        st.button(f"{name} example", on_click=use_example, args=(example,))

tweet = st.text_area("Tweet", key="tweet", placeholder="Paste a tweet here", max_chars=1000)
st.button("Highlight entities", type="primary")

if tweet.strip():
    tokenizer, bert, head = load_model()
    entities = find_entities(tweet, tokenizer, bert, head)
    with st.container(border=True):
        st.html(highlight(tweet, entities))
    if not entities:
        st.info("No entities found in this tweet.")
    if len(tokenizer(tweet).input_ids) > MAX_LENGTH:
        st.warning("This text is longer than the model can read, so the end was not checked.")

st.html(legend())
st.caption(
    "BERT (bert-base-cased) with a sequence labeling head trained on 7,093 annotated tweets. "
    "It makes mistakes, most often on locations and organizations."
)
