import pytest

from src.url import imitated_brand, is_official, split_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.Amazon.fr/", ("amazon.fr", "")),
        ("amazon.fr:443/panier?a=1", ("amazon.fr", "/panier?a=1")),
        ("https://paypal.com@site.ru/x", ("site.ru", "/x")),
        ("https://site.ru\\@paypal.com", ("site.ru", "\\@paypal.com")),
        ("https://site.ru?x=@paypal.com/", ("site.ru", "?x=@paypal.com/")),
        ("https://pаypal.com", ("xn--pypal-4ve.com", "")),  # « а » cyrillique
    ],
)
def test_split_url_finds_the_site_the_browser_opens(url, expected):
    assert split_url(url) == expected


@pytest.mark.parametrize("url", ["", "bonjour", "https://", "deux mots.fr", "é" * 80 + ".fr"])
def test_text_that_is_not_a_link_is_refused(url):
    with pytest.raises(ValueError):
        split_url(url)


@pytest.mark.parametrize(
    "url",
    ["impots.gouv.fr/accueil", "accounts.google.com/signin", "paypal.com/signin", "amazon.fr"],
)
def test_official_sites(url):
    assert is_official(*split_url(url))
    assert imitated_brand(split_url(url)[0]) is None


@pytest.mark.parametrize(
    "url",
    [
        "paypal.com.verify.ru",
        "notpaypal.com",
        "sites.google.com/view/banque",
        "google.com/url?q=http://site.ru",
        "github.com/inconnu/projet",
    ],
)
def test_look_alikes_and_user_pages_are_not_official(url):
    assert not is_official(*split_url(url))


@pytest.mark.parametrize(
    ("host", "brand"),
    [
        ("paypal-verify.tk", "paypal"),
        ("impots-gouv.info", "gouv"),
        ("gouv.ci", None),
        ("lemonde.fr", None),
    ],
)
def test_imitated_brand(host, brand):
    assert imitated_brand(host) == brand
