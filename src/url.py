"""Lecture d'une adresse web et reconnaissance des sites officiels.

Le modèle apprend sur des liens anciens où les sites français et les pages de connexion
sont surtout du phishing. La liste des adresses officielles corrige ces cas connus, et
permet de repérer un lien qui utilise le nom d'une marque sans lui appartenir.
"""

import html
import re

WORLD = ("com", "fr", "de", "es", "it", "be", "ch", "nl", "ca", "co.uk", "com.au", "co.jp")

# Nom de marque -> terminaisons de ses adresses officielles.
BRANDS: dict[str, tuple[str, ...]] = {
    "amazon": WORLD,
    "ameli": ("fr",),
    "bnpparibas": ("com", "net"),
    "boursobank": ("com",),
    "chronopost": ("fr",),
    "colissimo": ("fr",),
    "ebay": WORLD,
    "facebook": ("com",),
    "github": ("com",),
    "google": WORLD,
    "gouv": ("fr",),
    "instagram": ("com",),
    "labanquepostale": ("fr",),
    "laposte": ("fr", "net"),
    "leboncoin": ("fr",),
    "linkedin": ("com",),
    "microsoft": ("com",),
    "netflix": ("com",),
    "paypal": (*WORLD, "me"),
    "whatsapp": ("com",),
}

# Noms trop courants pour signaler une imitation (apple, orange, free...).
OTHER_OFFICIAL = {
    "apple.com",
    "ca-centrest.fr",
    "caf.fr",
    "caisse-epargne.fr",
    "credit-agricole.fr",
    "creditmutuel.fr",
    "edf.fr",
    "free.fr",
    "icloud.com",
    "live.com",
    "office.com",
    "orange.fr",
    "service-public.fr",
    "sfr.fr",
    "sncf-connect.com",
    "societegenerale.fr",
    "wikipedia.org",
    "youtube.com",
}

OFFICIAL = OTHER_OFFICIAL | {f"{name}.{end}" for name, ends in BRANDS.items() for end in ends}

# Marques qui possèdent leur propre terminaison : blog.google, mabanque.bnpparibas.
OWN_ENDINGS = ("bnpparibas", "google", "microsoft")

# Adresses nationales absentes de BRANDS (google.co.za, amazon.in) : ni officielles d'office,
# ni imitations. Le modèle décide.
NATIONAL = re.compile(r"(^|\.)(amazon|ebay|google)\.(com?\.)?[a-z]{2}$")

# Services où l'on met un site en ligne gratuitement, sous le nom du service.
FREE_HOSTING = (
    "blogspot.com",
    "duckdns.org",
    "firebaseapp.com",
    "framer.app",
    "github.io",
    "godaddysites.com",
    "netlify.app",
    "pages.dev",
    "r2.dev",
    "trycloudflare.com",
    "vercel.app",
    "web.app",
    "webflow.io",
    "weebly.com",
    "wixsite.com",
    "wordpress.com",
    "workers.dev",
)

# Sur ces sites, n'importe qui peut publier une page ou une redirection.
USER_CONTENT = (
    "docs.google.com",
    "drive.google.com",
    "script.google.com",
    "sites.google.com",
    "spreadsheets.google.com",
    "forms.office.com",
    "onedrive.live.com",
    "free.fr",
    "github.com",
)

# Liens raccourcis et QR codes : l'adresse ne dit rien de la destination.
SHORTENERS = (
    "bit.ly",
    "cutt.ly",
    "goo.gl",
    "is.gd",
    "l.ead.me",
    "lnkd.in",
    "ow.ly",
    "q-r.to",
    "qrco.de",
    "rb.gy",
    "rebrand.ly",
    "shorturl.at",
    "t.co",
    "t.ly",
    "tiny.cc",
    "tinyurl.com",
    "urlz.fr",
)

HOST = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)+")


def split_url(url: str) -> tuple[str, str]:
    """Sépare le site (sans www.) et la suite de l'adresse. ValueError si ce n'est pas un lien."""
    text = re.sub(r"^[a-z]+://", "", html.unescape(url.strip().strip("'\"")), flags=re.IGNORECASE)
    end = re.search(r"[/?#\\]", text)
    authority, rest = (text[: end.start()], text[end.start() :]) if end else (text, "")
    # Dans « paypal.com@site.ru », le navigateur ouvre site.ru.
    host = authority.rsplit("@", 1)[-1].split(":")[0].lower().rstrip(".").removeprefix("www.")
    if not host.isascii():
        host = host.encode("idna").decode()
    if not HOST.fullmatch(host):
        raise ValueError("Ce n'est pas une adresse web.")
    return host, "" if rest == "/" else rest


def belongs_to(host: str, domain: str) -> bool:
    return host == domain or host.endswith("." + domain)


def is_official(host: str, rest: str) -> bool:
    if any(belongs_to(host, site) for site in USER_CONTENT):
        return False
    if belongs_to(host, "google.com") and rest.startswith("/url"):  # redirection ouverte
        return False
    if host.rsplit(".", 1)[-1] in OWN_ENDINGS:
        return True
    labels = host.split(".")
    return any(".".join(labels[start:]) in OFFICIAL for start in range(len(labels)))


def is_shortened(host: str) -> bool:
    return any(belongs_to(host, site) for site in SHORTENERS)


def imitated_brand(host: str) -> str | None:
    """Marque citée dans le nom du site alors que le site ne lui appartient pas."""
    if NATIONAL.search(host) or belongs_to(host, "github.io") or is_official(host, ""):
        return None
    # « gouv.ci » est un État, « impots-gouv.info » une imitation.
    for name in re.split(r"[.-]", re.sub(r"(^|\.)gouv\.", ".", host)):
        if name in BRANDS and not any(belongs_to(host, f"{name}.{e}") for e in BRANDS[name]):
            return name
    return None


def free_hosting(host: str) -> str | None:
    """Service gratuit qui héberge le site, s'il fait partie de la liste."""
    return next((site for site in FREE_HOSTING if belongs_to(host, site)), None)


def find_links(text: str) -> list[str]:
    """Liens d'un message ou d'un fichier, sans doublon. Accepte hxxp:// et site[.]com."""
    text = text.replace("[.]", ".").replace("[:]", ":")
    found = re.findall(r"(?:h(?:tt|xx)ps?://|www\.)[^\s<>\"',;]+", text, flags=re.IGNORECASE)
    # Un fichier peut contenir une adresse nue par ligne ou par colonne.
    for word in re.split(r"[\s,;\"'<>]+", text):
        if re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?", word, flags=re.IGNORECASE):
            found.append(word)
    return list(dict.fromkeys(link.rstrip(".)!?]") for link in found))
