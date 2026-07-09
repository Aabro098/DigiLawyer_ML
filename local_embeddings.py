from __future__ import annotations

from pathlib import Path

import joblib
from langchain_core.embeddings import Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfEmbeddings(Embeddings):
    def __init__(self, vectorizer_path: Path, max_features: int = 8000):
        self.vectorizer_path = Path(vectorizer_path)
        self.max_features = max_features
        self.vectorizer = None

        if self.vectorizer_path.exists():
            self.load()

    def fit(self, texts):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=self.max_features,
            ngram_range=(1, 2),
        )
        self.vectorizer.fit(texts)
        self.save()
        return self

    def save(self):
        if self.vectorizer is None:
            raise ValueError("Vectorizer has not been fitted yet.")
        self.vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, self.vectorizer_path)

    def load(self):
        self.vectorizer = joblib.load(self.vectorizer_path)
        return self

    def _require_vectorizer(self):
        if self.vectorizer is None:
            self.load()

    def embed_documents(self, texts):
        self._require_vectorizer()
        return self.vectorizer.transform(texts).astype("float32").toarray().tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]