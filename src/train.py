"""Entraînement et test sur des sites jamais vus : python -m src.train"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import LINKS
from src.model import RESULTS, PhishingModel, is_flagged

FALSE_ALARMS = 0.01  # part de liens sains que l'on accepte de bloquer à tort


def main() -> None:
    links = pd.read_parquet(LINKS)
    train, validation, test = (links[links["part"] == p] for p in ("train", "validation", "test"))
    model = PhishingModel().fit(train)
    healthy = validation[~validation["phishing"]]
    model.threshold = float(np.quantile(model.risk(healthy), 1 - FALSE_ALARMS))
    model.save()

    truth, risk = test["phishing"].to_numpy(), model.risk(test)
    flagged = is_flagged(test, risk, model.threshold)
    french = ~truth & test["host"].str.endswith(".fr").to_numpy()
    results = {
        "train_links": len(train),
        "test_links": len(test),
        "test_sites": int(test["host"].nunique()),
        "test_from": test["date"].min()[:10],
        "test_to": test["date"].max()[:10],
        "auc": roc_auc_score(truth, risk),
        "threshold": model.threshold,
        "caught": flagged[truth].mean(),
        "caught_or_doubtful": (flagged | (risk >= 0.5))[truth].mean(),
        "false_alarms": flagged[~truth].mean(),
        "false_alarms_home_pages": flagged[~truth & (test["rest"] == "").to_numpy()].mean(),
        "false_alarms_french_sites": flagged[french].mean(),
        "french_sites": int(french.sum()),
    }
    rounded = {k: round(v, 4) if isinstance(v, float) else v for k, v in results.items()}
    RESULTS.write_text(json.dumps(rounded, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rounded, indent=2))


if __name__ == "__main__":
    main()
