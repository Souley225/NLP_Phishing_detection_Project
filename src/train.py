"""Entraînement puis test sur des sites jamais vus : python -m src.train"""

import numpy as np
import pandas as pd

from src.data import LINKS
from src.evaluate import evaluate, save
from src.model import RESULTS, PhishingModel

FALSE_ALARMS = 0.01  # part de liens sains que l'on accepte de bloquer à tort


def main() -> None:
    links = pd.read_parquet(LINKS)
    train, validation = (links[links["part"] == part] for part in ("train", "validation"))
    model = PhishingModel().fit(train)
    healthy = validation[~validation["phishing"]]
    model.threshold = float(np.quantile(model.risk(healthy), 1 - FALSE_ALARMS))
    model.save()
    save(evaluate(model, links))
    print(RESULTS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
