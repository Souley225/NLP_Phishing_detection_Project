"""Téléchargement et préparation des liens : python -m src.data

Source : https://huggingface.co/datasets/phreshphish/phreshphish (CC BY 4.0)
Le jeu complet pèse 36 Go à cause du contenu des pages. On lit seulement l'adresse,
la classe et la date, soit une petite partie de chaque fichier.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from src.url import split_url

DATASET = "datasets/phreshphish/phreshphish"
REVISION = "eca603e0ecd4f698f8d4d226c088659e72681239"  # version du 24 octobre 2026
LINKS = "data/links.parquet"
VALIDATION_SHARE = 0.1


def read_columns(path: str) -> pd.DataFrame:
    with HfFileSystem().open(path, revision=REVISION, block_size=2**20) as file:
        rows = pq.read_table(file, columns=["url", "label", "date"]).to_pandas()
    part = "test" if "/test-" in path else "train"
    return rows.assign(phishing=rows["label"] == "phish", part=part)


def download() -> pd.DataFrame:
    files = HfFileSystem().glob(f"{DATASET}@{REVISION}/data/*.parquet")
    with ThreadPoolExecutor(16) as pool:
        return pd.concat(pool.map(read_columns, sorted(files)), ignore_index=True)


def parse(url: str) -> tuple[str | None, str | None]:
    try:
        return split_url(url)
    except ValueError:
        return None, None


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par lien lisible, sans doublon ni lien classé des deux façons."""
    links = pd.DataFrame([parse(url) for url in raw["url"]], columns=["host", "rest"])
    links = pd.concat([links, raw.drop(columns="url").reset_index(drop=True)], axis=1)
    links = links.dropna(subset=["host"])
    classes = links.groupby(["host", "rest"])["phishing"].transform("nunique")
    return links[classes == 1].drop_duplicates(["host", "rest"]).reset_index(drop=True)


def split_by_site(links: pd.DataFrame) -> pd.DataFrame:
    """Le test ne contient que des sites absents de l'entraînement.

    Une part des sites d'entraînement sert de validation, pour choisir le seuil d'alerte.
    """
    train = links["part"] == "train"
    known = set(links.loc[train, "host"])
    links = links[train | ~links["host"].isin(known)].copy()
    sites = np.array(sorted(known))
    count = int(VALIDATION_SHARE * len(sites))
    validation = set(np.random.default_rng(0).choice(sites, count, replace=False))
    links.loc[links["host"].isin(validation), "part"] = "validation"
    return links


def add_home_pages(links: pd.DataFrame) -> pd.DataFrame:
    """Ajoute la page d'accueil de chaque site sain.

    Dans le jeu, 45 % des liens de phishing sont des pages d'accueil, contre 7 % des liens
    sains. Sans cet ajout, le modèle se méfierait de toutes les adresses courtes.
    """
    suspect = links.groupby("host")["phishing"].transform("any")
    homes = links[~suspect].drop_duplicates("host").assign(rest="")
    return pd.concat([links, homes]).drop_duplicates(["host", "rest"]).reset_index(drop=True)


if __name__ == "__main__":
    links = add_home_pages(split_by_site(clean(download())))
    links["date"] = links["date"].astype(str)
    links[["host", "rest", "phishing", "part", "date"]].to_parquet(LINKS, index=False)
    print(links.groupby(["part", "phishing"])["date"].agg(["size", "min", "max"]))
