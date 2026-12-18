import json
import re
from functools import cache

import numpy as np


@cache
def stop_words():
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def preprocess_text(text, remove_stopwords):
    import nltk

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^A-Za-z]+", " ", text).lower()
    tokens = nltk.word_tokenize(text)
    if remove_stopwords:
        words = stop_words()
        tokens = [token for token in tokens if token not in words]
    return tokens


def load_texts(path):
    ids = []
    texts = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            ids.append(record["_id"])
            texts.append(preprocess_text(record["text"], remove_stopwords=True))
    return ids, texts


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return np.divide(
        embeddings,
        norms,
        out=np.zeros_like(embeddings),
        where=norms != 0,
    )


def cosine_similarities(query, docs):
    scores = []
    query_norm = np.linalg.norm(query)
    for doc in docs:
        denominator = query_norm * np.linalg.norm(doc)
        if denominator == 0:
            scores.append(0.0)
        else:
            scores.append(np.dot(query, doc) / denominator)
    return scores


def cosine_similarity_matrix(query, corpus):
    return corpus @ query


def top_k_indices(scores, k):
    if k <= 0 or len(scores) == 0:
        return np.empty(0, dtype=np.intp)
    k = min(k, len(scores))
    candidates = np.argpartition(-scores, k - 1)[:k]
    cutoff = scores[candidates].min()
    higher = candidates[scores[candidates] > cutoff]
    tied = np.flatnonzero(scores == cutoff)[:k - len(higher)]
    selected = np.concatenate((higher, tied))
    return selected[np.lexsort((selected, -scores[selected]))]
