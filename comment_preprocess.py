
import re
import nltk
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from trnlp import TrnlpWord
import youtube_data as yd
from gensim.models import Word2Vec
import numpy as np

stop_words = set(stopwords.words('turkish'))

# def stop_words():
#     df = pd.read_json("turkish_stopwords.json")
#     return df



stemming=TrnlpWord()

def build_model(sentences_tokens, vector_size, min_count, window, sg, epochs):

    model = Word2Vec(
        sentences=sentences_tokens,
        min_count=min_count,
        vector_size=vector_size,
        window=window,
        seed=42,
        workers=1,
        sg=sg)

    model.train(sentences_tokens, total_examples=len(sentences_tokens), epochs=epochs)
    return model



def sentence_to_vec(tokens, model):
    vectors = []
    for t in tokens:
        if t in model.wv:
            vectors.append(model.wv[t])
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def stemming_tokens(token):
    stemming.setword(token)
    stem = stemming.get_stem
    if stem:
        return stem
    return token

def clean_text(text):
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    text = re.sub(r"[^a-zçğıöşü0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):

    text = clean_text(text)
    tokens = word_tokenize(text, language="turkish")

    processed = []
    for t in tokens:
        if len(t) < 2:
            continue
        if t in stop_words:
            continue

        lemma = stemming_tokens(t)
        processed.append(lemma)

    return processed


