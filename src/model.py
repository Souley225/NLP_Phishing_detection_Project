"""Détection de phishing à partir du texte du lien, avec l'explication de chaque verdict."""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.url import imitated_brand, is_official, is_shortened, split_url

MODEL = "models/phishing.joblib"
RESULTS = Path("reports/results.json")
NGRAMS = (2, 5)


@dataclass
class Verdict:
    host: str
    rest: str
    risk: float
    label: str  # officiel, phishing, raccourci, douteux ou rien à signaler
    brand: str | None  # marque imitée
    weights: npt.NDArray[np.float64]  # effet de chaque lettre de host + rest


def is_flagged(
    links: pd.DataFrame, risk: npt.NDArray[np.float64], threshold: float
) -> npt.NDArray[np.bool_]:
    """Décision finale : une adresse officielle est acceptée, une imitation de marque refusée.

    Un lien raccourci n'est jamais déclaré phishing : on ne connaît pas sa destination.
    """
    spared = [
        is_official(host, rest) or is_shortened(host)
        for host, rest in zip(links["host"], links["rest"], strict=True)
    ]
    imitation = links["host"].map(imitated_brand).notna().to_numpy()
    return ((risk >= threshold) | imitation) & ~np.array(spared, dtype=bool)


class PhishingModel:
    """Régression logistique sur les fragments de 2 à 5 lettres, le site et la suite à part."""

    def __init__(self, max_features: int = 40_000, min_df: int = 5) -> None:
        self.vectorizers = [
            TfidfVectorizer(
                analyzer="char",
                ngram_range=NGRAMS,
                max_features=max_features,
                min_df=min_df,
                sublinear_tf=True,
                dtype=np.float32,
            )
            for _ in range(2)
        ]
        self.classifier = LogisticRegression(C=3, solver="liblinear", max_iter=200)
        self.threshold = 0.5

    @staticmethod
    def texts(links: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """^ et $ marquent le début et la fin : « ^paypal » n'est pas « -paypal »."""
        return "^" + links["host"] + "$", links["rest"] + "$"

    def fit(self, links: pd.DataFrame) -> Self:
        pairs = zip(self.vectorizers, self.texts(links), strict=True)
        features = sp.hstack([v.fit_transform(text) for v, text in pairs]).tocsr()
        self.classifier.fit(features, links["phishing"])
        return self

    def risk(self, links: pd.DataFrame) -> npt.NDArray[np.float64]:
        pairs = zip(self.vectorizers, self.texts(links), strict=True)
        features = sp.hstack([v.transform(text) for v, text in pairs]).tocsr()
        return self.classifier.predict_proba(features)[:, 1]

    def letter_weights(self, host: str, rest: str) -> npt.NDArray[np.float64]:
        """Partage l'effet de chaque fragment entre ses lettres. Positif : vers le phishing."""
        first = len(self.vectorizers[0].vocabulary_)
        coefs = np.split(self.classifier.coef_[0], [first])
        parts = []
        for vectorizer, coef, text in zip(
            self.vectorizers, coefs, (f"^{host}$", f"{rest}$"), strict=True
        ):
            values = vectorizer.transform([text]).toarray()[0]
            letters = np.zeros(len(text))
            places: dict[int, list[tuple[int, int]]] = {}
            for size in range(NGRAMS[0], NGRAMS[1] + 1):
                for start in range(len(text) - size + 1):
                    column = vectorizer.vocabulary_.get(text[start : start + size].lower())
                    if column is not None:
                        places.setdefault(column, []).append((start, size))
            for column, found in places.items():
                for start, size in found:
                    effect = values[column] * coef[column] / len(found) / size
                    letters[start : start + size] += effect
            parts.append(letters)
        site, path = parts
        # Les marques ^ et $ rendent leur effet à la lettre voisine.
        site[1] += site[0]
        site[-2] += site[-1]
        if rest:
            path[-2] += path[-1]
        return np.concatenate([site[1:-1], path[:-1]])

    def labels(self, links: pd.DataFrame, risk: npt.NDArray[np.float64]) -> list[str]:
        """Verdict de chaque lien, dans la même règle que is_flagged."""
        flagged = is_flagged(links, risk, self.threshold)
        labels = []
        for host, rest, value, flag in zip(
            links["host"], links["rest"], risk, flagged, strict=True
        ):
            if is_official(host, rest):
                labels.append("officiel")
            elif is_shortened(host):
                labels.append("raccourci")
            elif flag:
                labels.append("phishing")
            else:
                labels.append("douteux" if value >= 0.5 else "rien à signaler")
        return labels

    def check(self, url: str) -> Verdict:
        host, rest = split_url(url)
        link = pd.DataFrame({"host": [host], "rest": [rest]})
        risk = self.risk(link)
        label = self.labels(link, risk)[0]
        weights = self.letter_weights(host, rest)
        return Verdict(host, rest, float(risk[0]), label, imitated_brand(host), weights)

    def check_all(self, urls: list[str]) -> pd.DataFrame:
        """Une ligne par lien lisible : url, host, rest, risk, label, brand."""
        rows = []
        for url in urls:
            try:
                rows.append((url, *split_url(url)))
            except ValueError:
                continue
        links = pd.DataFrame(rows, columns=["url", "host", "rest"])
        if links.empty:
            return links
        risk = self.risk(links)
        return links.assign(
            risk=risk, label=self.labels(links, risk), brand=links["host"].map(imitated_brand)
        )

    def save(self, path: str = MODEL) -> None:
        for vectorizer in self.vectorizers:
            vectorizer.vocabulary_ = {k: int(v) for k, v in vectorizer.vocabulary_.items()}
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str = MODEL) -> "PhishingModel":
        return joblib.load(path)
