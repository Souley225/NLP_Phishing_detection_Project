"""Mesures sur les liens de test, sans réentraîner : python -m src.evaluate"""

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import LINKS
from src.model import RESULTS, PhishingModel, is_flagged
from src.url import free_hosting, imitated_brand

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]


def rates(flagged: pd.Series, groups: pd.Series, top: int = 10) -> list[dict[str, Any]]:
    """Nombre de liens et part bloquée pour les groupes les plus fréquents."""
    table = flagged.groupby(groups).agg(["size", "mean"]).nlargest(top, "size")
    return [
        {"name": str(name), "links": int(size), "caught": round(float(mean), 4)}
        for name, size, mean in table.itertuples()
    ]


def evaluate(model: PhishingModel, links: pd.DataFrame) -> dict[str, Any]:
    test = links[links["part"] == "test"].reset_index(drop=True)
    truth, risk = test["phishing"].to_numpy(), model.risk(test)
    test["flagged"] = is_flagged(test, risk, model.threshold)
    phishing, healthy = test[truth], test[~truth]
    french = healthy["host"].str.endswith(".fr")
    hosting = test["host"].map(free_hosting)
    home = np.where(phishing["rest"] == "", "Page d'accueil", "Page précise")

    # Les règles sur les adresses ne dépendent pas du seuil : on les applique une fois.
    imitation = is_flagged(test, risk, np.inf)
    judged = is_flagged(test, risk, -np.inf)
    curve = []
    for threshold in sorted([*THRESHOLDS, model.threshold]):
        flagged = imitation | (judged & (risk >= threshold))
        curve.append(
            {
                "threshold": threshold,
                "caught": flagged[truth].mean(),
                "false_alarms": flagged[~truth].mean(),
            }
        )
    results = {
        "train_links": int((links["part"] == "train").sum()),
        "test_links": len(test),
        "test_sites": int(test["host"].nunique()),
        "test_from": test["date"].min()[:10],
        "test_to": test["date"].max()[:10],
        "auc": roc_auc_score(truth, risk),
        "threshold": model.threshold,
        "caught": phishing["flagged"].mean(),
        "caught_or_doubtful": (test["flagged"] | (risk >= 0.5))[truth].mean(),
        "false_alarms": healthy["flagged"].mean(),
        "false_alarms_home_pages": healthy.loc[healthy["rest"] == "", "flagged"].mean(),
        "false_alarms_french_links": healthy.loc[french, "flagged"].mean(),
        "french_links": int(french.sum()),
        "phishing_links": len(phishing),
        "phishing_sites": int(phishing["host"].nunique()),
        "free_hosting": int(hosting[truth].notna().sum()),
        "free_hosting_healthy": int(hosting[~truth].notna().sum()),
        "free_hosting_false_alarms": healthy.loc[hosting.notna(), "flagged"].mean(),
        "curve": curve,
        "months": rates(phishing["flagged"], phishing["date"].str[:7]),
        "months_healthy": rates(healthy["flagged"], healthy["date"].str[:7]),
        "hosting": rates(phishing["flagged"], hosting[truth], 8),
        "brands": rates(phishing["flagged"], phishing["host"].map(imitated_brand), 8),
        "endings": rates(phishing["flagged"], "." + phishing["host"].str.rsplit(".", n=1).str[-1]),
        "pages": rates(phishing["flagged"], pd.Series(home, index=phishing.index)),
    }
    return json.loads(json.dumps(results), parse_float=lambda x: round(float(x), 4))


def save(results: dict[str, Any]) -> None:
    text = json.dumps(results, indent=2, ensure_ascii=False)
    RESULTS.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    save(evaluate(PhishingModel.load(), pd.read_parquet(LINKS)))
    print(RESULTS.read_text(encoding="utf-8"))
