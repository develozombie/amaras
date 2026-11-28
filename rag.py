"""Local TF-IDF retrieval; private catalog rows never leave this index."""

import re
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def normalize(text: str) -> str:
    return "".join(char for char in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(char) != "Mn")


def expand_query(text: str) -> str:
    text = normalize(text)
    synonyms = {
        r"esponj\w*|encresp\w*|humedad": "frizz control humedad",
        r"sec[oa]s?|resequedad|deshidrat\w*": "hidratacion hidratante nutricion",
        r"riz[oa]s?|definir|definicion": "rizos definicion Diosa Rulosa",
        r"maltrat\w*|danad\w*|tintur\w*|tenid\w*": "reparacion restauracion dano",
        r"gras[ao]\w*|sebo": "purificacion raices",
        r"quiebr\w*|quebradiz\w*|larg[oa]": "fortaleza largo",
    }
    return text + " " + " ".join(value for pattern, value in synonyms.items() if re.search(pattern, text))


class RagIndex:
    def __init__(self, documents: list[dict]):
        if not documents or any(not item.get("text") or not item.get("id") for item in documents):
            raise ValueError("El índice RAG requiere documentos identificados y no vacíos.")
        self.documents = documents
        self.vectorizer = TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([item["text"] for item in documents])

    def search(self, query: str, k: int = 3) -> list[dict]:
        scores = linear_kernel(self.vectorizer.transform([expand_query(query)]), self.matrix)[0]
        indices = np.argsort(-scores, kind="stable")[:k]
        return [{**self.documents[i], "score": round(float(scores[i]), 5)} for i in indices if scores[i] > 0]
