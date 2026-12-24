import numpy as np
import pandas as pd
import pytest

from src.data import add_home_pages, clean, split_by_site
from src.model import PhishingModel


@pytest.fixture(scope="module")
def model() -> PhishingModel:
    return PhishingModel.load()


@pytest.mark.parametrize(
    ("url", "label"),
    [
        ("https://www.impots.gouv.fr/accueil", "officiel"),
        ("https://www.paypal.com/signin", "officiel"),
        ("https://www.lemonde.fr/international/", "rien à signaler"),
        ("https://bit.ly/3xYz12", "raccourci"),
        ("http://paypal-verify.tk/account/confirm", "phishing"),
        ("https://paypal.com@site.ru/webscr/login.php", "phishing"),
        ("http://secure-login-apple.com.verify-id.ru/webscr?cmd=login", "phishing"),
    ],
)
def test_known_links(model, url, label):
    assert model.check(url).label == label


def test_a_list_gives_the_same_verdicts_as_single_links(model):
    urls = ["http://paypal-verify.tk/confirm", "impots.gouv.fr", "https://bit.ly/3x", "deux mots"]
    table = model.check_all(urls)
    assert len(table) == 3
    for row in table.itertuples():
        single = model.check(row.url)
        assert (single.label, single.risk) == (row.label, pytest.approx(row.risk))
    assert model.check_all([]).empty


@pytest.mark.parametrize("url", ["http://amaz0n-security.info/update/Account", "lemonde.fr"])
def test_letter_weights_add_up_to_the_risk(model, url):
    verdict = model.check(url)
    assert len(verdict.weights) == len(verdict.host + verdict.rest)
    # Le reste du score est la constante du modèle et, sans page, l'effet du « $ » final seul.
    score = verdict.weights.sum() + model.classifier.intercept_[0]
    assert 1 / (1 + np.exp(-score)) == pytest.approx(verdict.risk, abs=1e-4)


def test_clean_keeps_one_row_per_link_and_drops_contradictions():
    raw = pd.DataFrame(
        {
            "url": ["http://www.a.fr/", "a.fr", "b.fr/x", "b.fr/x", "pas un lien"],
            "phishing": [False, False, True, False, True],
        }
    )
    assert clean(raw)[["host", "rest"]].values.tolist() == [["a.fr", ""]]


def test_test_sites_are_never_in_training():
    links = pd.DataFrame(
        {
            "host": ["a.fr", "a.fr", "b.fr"],
            "rest": ["/1", "/2", "/1"],
            "phishing": [False, False, True],
            "part": ["train", "test", "test"],
        }
    )
    parts = split_by_site(links)
    assert parts.loc[parts["part"] == "test", "host"].tolist() == ["b.fr"]


def test_home_pages_are_added_for_healthy_sites_only():
    links = pd.DataFrame(
        {
            "host": ["a.fr", "b.fr", "b.fr"],
            "rest": ["/1", "/1", "/2"],
            "phishing": [False, False, True],
        }
    )
    homes = add_home_pages(links)
    assert homes.loc[homes["rest"] == "", "host"].tolist() == ["a.fr"]
