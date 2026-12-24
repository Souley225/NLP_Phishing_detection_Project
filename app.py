"""Interface Streamlit : streamlit run app.py"""

import html
import json
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import RESULTS, PhishingModel, Verdict
from src.url import find_links, free_hosting

INK, MUTED, RULE = "#101114", "#5D626B", "#CDD0D5"
RED, BLUE, GREY = "#D7141A", "#1F5FA8", "#B4B8BF"
VERDICTS = {
    "phishing": (RED, "#FFFFFF", "Phishing probable", "N'ouvrez pas ce lien."),
    "douteux": (
        "#F5B700",
        INK,
        "Adresse douteuse",
        "Passez par le site officiel plutôt que par ce lien.",
    ),
    "raccourci": (
        "#F5B700",
        INK,
        "Destination cachée",
        "Un lien raccourci ne dit pas où il mène. Ouvrez-le seulement si vous l'attendiez.",
    ),
    "rien à signaler": (
        "#DDE1E6",
        INK,
        "Rien à signaler dans l'adresse",
        "Une adresse banale peut quand même cacher un site piégé.",
    ),
    "officiel": ("#0E7A4B", "#FFFFFF", "Adresse officielle", "Ce site est dans la liste vérifiée."),
}
EXAMPLES = {
    "Fausse connexion PayPal": "http://paypal-verify.tk/account/confirm",
    "Faux site des impôts": "https://impots-gouv.remboursement-info.com/connexion",
    "Vrai site des impôts": "https://www.impots.gouv.fr/accueil",
    "Article de presse": "https://www.lemonde.fr/international/",
}
MESSAGE = """Colis en attente : réglez 1,99 € sur http://colissimo-livraison.top/suivi
Votre compte est limité, confirmez ici http://paypal-verify.tk/account/confirm
Remboursement disponible : https://impots-gouv.remboursement-info.com/connexion
Votre avis d'impôt : https://www.impots.gouv.fr/accueil
Invitation : https://bit.ly/3xYz12
À lire : https://www.lemonde.fr/international/"""
MAX_LINKS = 5000
MONTHS = {"09": "septembre", "10": "octobre", "11": "novembre", "12": "décembre"}

STYLE = f"""<style>
.block-container {{max-width:1080px; padding-top:5rem}}
h1 {{font-size:clamp(2.1rem,5vw,3.4rem)!important; line-height:1.02!important;
  letter-spacing:-.02em}}
h2 {{font-size:1.55rem!important; padding-top:2.4rem!important}}
.st-key-scan {{background:{INK}; padding:1.4rem 1.5rem 1.5rem}}
.st-key-scan label p {{color:#fff; font-size:1rem}}
.st-key-scan input {{font-family:'IBM Plex Mono',monospace; font-size:1.05rem}}
.st-key-scan button {{background:transparent; color:#fff; border-color:#5D626B}}
.verdict {{display:grid; grid-template-columns:1fr auto; gap:.4rem 2rem; align-items:end;
  padding:1.4rem 1.5rem; margin-top:-1rem}}
.verdict h3 {{font:700 clamp(1.7rem,4vw,2.6rem)/1.05 'IBM Plex Sans Condensed',sans-serif; margin:0;
  padding:0}}
.verdict p {{margin:.35rem 0 0; font-size:1.05rem}}
.verdict .risk {{font:700 clamp(2.4rem,6vw,3.8rem)/.9 'IBM Plex Sans Condensed',sans-serif}}
.verdict small {{font-size:.88rem}}
.link {{font-family:'IBM Plex Mono',monospace; font-size:clamp(1.1rem,3vw,1.7rem); line-height:1.7;
  overflow-wrap:anywhere; margin:0}}
.link .host {{border-bottom:4px solid {INK}; font-weight:600}}
.facts {{display:flex; flex-wrap:wrap; gap:1rem 0; border-top:1px solid {INK};
  border-bottom:1px solid {RULE}}}
.facts div {{flex:1 1 11rem; padding:.8rem 1.2rem .9rem 0}}
.facts b {{display:block; font:700 2.1rem/1.1 'IBM Plex Sans Condensed',sans-serif}}
.facts span {{color:{MUTED}; font-size:.94rem}}
</style>"""


# Données et mise en forme -----------------------------------------------------------------


@st.cache_resource
def load_model() -> PhishingModel:
    return PhishingModel.load()


@st.cache_data
def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def percent(value: float, digits: int = 0) -> str:
    return f"{100 * value:.{digits}f}\u00a0%".replace(".", ",")


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", "\u202f")


def facts(*items: tuple[str, str]) -> None:
    cells = "".join(f"<div><b>{value}</b><span>{text}</span></div>" for value, text in items)
    st.html(f'<div class="facts">{cells}</div>')


def show(fig: go.Figure, height: int, **layout: Any) -> None:
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        font={"family": "IBM Plex Sans, sans-serif", "size": 14, "color": INK},
        separators=",\u202f",
        dragmode=False,
        showlegend=False,
        hoverlabel={"bgcolor": INK, "font": {"color": "#FFFFFF"}},
    )
    fig.update_xaxes(gridcolor="#E6E8EB", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#E6E8EB", zeroline=False, automargin=True)
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def bars(values: pd.Series, texts: list[str], colors: str | list[str], height: int) -> None:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=list(range(len(values))),
            orientation="h",
            text=texts,
            textposition="outside",
            cliponaxis=False,
            marker={"color": colors},
            width=0.62,
            customdata=[html.escape(str(name)) for name in values.index],
            hovertemplate="%{customdata} : %{text}<extra></extra>",
        )
    )
    low, high = min(values.min(), 0), max(values.max(), 0)
    margin = 0.3 * (high - low)
    fig.update_xaxes(visible=False, range=[low - margin * (low < 0), high + margin * (high > 0)])
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        tickvals=list(range(len(values))),
        ticktext=[html.escape(str(name)) for name in values.index],
    )
    show(fig, height)


# Vérifier un lien -------------------------------------------------------------------------


def words(verdict: Verdict) -> pd.Series:
    """Effet de chaque mot du lien, les plus forts d'abord."""
    text = verdict.host + verdict.rest
    found = [
        (m.group(), verdict.weights[m.start() : m.end()].sum())
        for m in re.finditer(r"[^\W_]+", text)
    ]
    effects = pd.DataFrame(found, columns=["word", "effect"]).groupby("word")["effect"].sum()
    return effects.sort_values(key=abs, ascending=False).head(6)


def painted_link(verdict: Verdict) -> str:
    """Le lien, chaque lettre colorée selon son effet, le site réel souligné."""
    strongest = np.abs(verdict.weights).max() or 1
    letters = []
    for letter, weight in zip(verdict.host + verdict.rest, verdict.weights, strict=True):
        color = "215,20,26" if weight > 0 else "31,95,168"
        opacity = 0.5 * abs(weight) / strongest
        letters.append(
            f'<span style="background:rgba({color},{opacity:.2f})">{html.escape(letter)}</span>'
        )
    size = len(verdict.host)
    return (
        f'<p class="link"><span class="host">{"".join(letters[:size])}</span>'
        f"{''.join(letters[size:])}</p>"
    )


def render_verdict(verdict: Verdict) -> None:
    background, color, title, advice = VERDICTS[verdict.label]
    risk = ""
    if verdict.label not in ("officiel", "raccourci"):
        risk = f'<div><div class="risk">{percent(verdict.risk)}</div><small>de risque</small></div>'
    st.html(
        f'<div class="verdict" style="background:{background}; color:{color}"><div>'
        f"<h3>{title}</h3><p>{advice}</p></div>{risk}</div>"
    )


def render_reasons(verdict: Verdict) -> None:
    host = html.escape(verdict.host)
    if verdict.label in ("officiel", "raccourci"):
        st.header("Le site qui s'ouvrirait")
        st.html(f'<p class="link"><span class="host">{host}</span>{html.escape(verdict.rest)}</p>')
        return
    effects = words(verdict)
    alarming = effects[effects > 0].index[:2]
    if verdict.brand:
        title = f"Il se sert du nom « {verdict.brand} » sans être son site"
    elif verdict.label != "rien à signaler" and len(alarming):
        title = "Ce qui alerte : " + " et ".join(f"« {word} »" for word in alarming)
    else:
        title = "Ce que le modèle a lu"
    st.header(title)
    st.html(painted_link(verdict))
    st.write(
        f"Le navigateur ouvrirait **{verdict.host}** (souligné). En rouge, ce qui ressemble à "
        "du phishing. En bleu, ce qui rassure."
    )
    service = free_hosting(verdict.host)
    if service:
        st.write(
            f"N'importe qui peut créer un site gratuit sur {service}. Le modèle se méfie de "
            "toutes ces adresses, y compris des sites honnêtes."
        )
    if effects.empty:
        return
    st.markdown("**Les mots qui pèsent le plus**")
    colors = [RED if effect > 0 else BLUE for effect in effects]
    texts = ["alerte" if effect > 0 else "rassure" for effect in effects]
    bars(effects, texts, colors, 38 * len(effects) + 15)


def link_page() -> None:
    st.title("Ce lien est-il dangereux\u202f?")
    st.write("L'adresse est analysée comme un texte. Le site n'est jamais ouvert.")
    st.session_state.setdefault("url", next(iter(EXAMPLES.values())))
    with st.container(key="scan"):
        st.text_input("Collez le lien sans l'ouvrir", key="url", max_chars=2048)
        with st.container(horizontal=True):
            for name, url in EXAMPLES.items():
                st.button(name, on_click=st.session_state.update, args=({"url": url},))
    try:
        verdict = load_model().check(st.session_state["url"])
    except ValueError:
        st.warning("Ce texte n'est pas une adresse web. Exemple : https://www.site.fr/page")
        return
    render_verdict(verdict)
    render_reasons(verdict)


# Vérifier une liste -----------------------------------------------------------------------


def list_page() -> None:
    st.title("Vérifier un message ou une liste de liens")
    left, right = st.columns([3, 2], gap="large")
    with left:
        text = st.text_area(
            "Collez un e-mail, un SMS ou des liens", MESSAGE, height=210, max_chars=200_000
        )
    with right:
        file = st.file_uploader("Ou déposez un fichier (.txt, .csv, .eml)", ["txt", "csv", "eml"])
        st.write("Les liens sont trouvés dans le texte, même écrits hxxp:// ou site[.]com.")
    if file:
        text = file.getvalue().decode("utf-8", errors="replace")
    urls = find_links(text)
    if len(urls) > MAX_LINKS:
        st.warning(
            f"{number(len(urls))} liens trouvés, les {number(MAX_LINKS)} premiers sont vérifiés."
        )
    links = load_model().check_all(urls[:MAX_LINKS])
    if links.empty:
        st.warning("Aucun lien trouvé dans ce texte.")
        return

    order = {name: rank for rank, name in enumerate(VERDICTS)}
    links = links.assign(order=links["label"].map(order)).sort_values(
        ["order", "risk"], ascending=[True, False]
    )
    counts = links["label"].value_counts()
    bad = int(counts.get("phishing", 0))
    st.header(
        f"{number(bad)} lien{'s' if bad > 1 else ''} à bloquer sur {number(len(links))}"
        if bad
        else f"Aucun lien à bloquer sur {number(len(links))}"
    )
    st.html(
        '<div style="display:flex; height:2.6rem">'
        + "".join(
            f'<div style="flex:{counts[name]}; background:{VERDICTS[name][0]}"></div>'
            for name in VERDICTS
            if name in counts
        )
        + "</div><p>"
        + " &emsp;".join(
            f'<span style="color:{VERDICTS[name][0]}">■</span> {name} : {number(counts[name])}'
            for name in VERDICTS
            if name in counts
        )
        + "</p>"
    )
    chosen = st.pills(
        "Verdict",
        [name for name in VERDICTS if name in counts],
        selection_mode="multi",
        label_visibility="collapsed",
    )
    shown = links[links["label"].isin(chosen)] if chosen else links
    # Un score n'a pas de sens pour une adresse officielle ou raccourcie.
    judged = ~shown["label"].isin(["officiel", "raccourci"])
    table = pd.DataFrame(
        {
            "verdict": shown["label"],
            "risque": (100 * shown["risk"]).where(judged).round(1),
            "site": shown["host"],
            "page": shown["rest"],
            "marque imitée": shown["brand"].fillna(""),
        }
    ).reset_index(drop=True)
    picked = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="links",
        column_config={
            "verdict": "Verdict",
            "risque": st.column_config.ProgressColumn(
                "Risque", format="%.0f %%", min_value=0, max_value=100
            ),
            "site": "Site réel",
            "page": "Page",
            "marque imitée": "Marque imitée",
        },
    )
    # hxxp : le lien ne s'ouvre pas d'un clic dans un tableur.
    st.download_button(
        "Télécharger les verdicts (CSV)",
        table.assign(lien=shown["url"].str.replace("http", "hxxp", n=1).tolist())
        .to_csv(index=False)
        .encode("utf-8-sig"),
        "verdicts.csv",
        "text/csv",
    )
    if picked["selection"]["rows"]:
        verdict = load_model().check(shown.iloc[picked["selection"]["rows"][0]]["url"])
        render_verdict(verdict)
        render_reasons(verdict)


# Régler l'alerte --------------------------------------------------------------------------


def threshold_page() -> None:
    results = load_results()
    curve = pd.DataFrame(results["curve"]).set_index("threshold")
    st.title("Bloquer plus, ou déranger moins")
    st.write(
        "Un filtre plus strict arrête plus de phishing, mais bloque aussi plus de liens sains. "
        "Entrez votre volume pour voir l'effet sur une journée."
    )
    left, middle, right = st.columns(3, gap="large")
    volume = left.number_input("Liens reçus par jour", 100, 10_000_000, 10_000, 1000)
    share = middle.number_input("Dont phishing (%)", 0.1, 50.0, 2.0, 0.5) / 100
    level = right.select_slider(
        "Bloquer à partir de ce risque",
        list(curve.index),
        results["threshold"],
        format_func=percent,
    )
    point = curve.loc[level]
    bad, good = volume * share, volume * (1 - share)
    blocked, wrong = bad * point["caught"], good * point["false_alarms"]
    facts(
        (number(blocked), "liens de phishing bloqués par jour"),
        (number(bad - blocked), "liens de phishing qui passent"),
        (number(wrong), "liens sains bloqués à tort"),
        (percent(blocked / (blocked + wrong)), "des liens bloqués sont vraiment du phishing"),
    )

    st.header("Chaque point est un réglage possible")
    fig = go.Figure(
        go.Scatter(
            x=100 * curve["false_alarms"],
            y=100 * curve["caught"],
            mode="lines+markers",
            line={"color": GREY, "width": 3},
            marker={"size": 9, "color": GREY},
            customdata=[percent(value) for value in curve.index],
            hovertemplate="Seuil %{customdata}<br>%{y:.1f} % du phishing bloqué<br>"
            "%{x:.2f} % des liens sains bloqués<extra></extra>",
        )
    )
    fig.add_scatter(
        x=[100 * point["false_alarms"]],
        y=[100 * point["caught"]],
        mode="markers+text",
        marker={"size": 20, "color": RED},
        text=[f"seuil {percent(level)}"],
        textposition="bottom right",
        textfont={"size": 16},
        hoverinfo="skip",
    )
    fig.update_xaxes(title="Liens sains bloqués à tort", ticksuffix=" %", range=[-0.4, 18])
    fig.update_yaxes(title="Phishing bloqué", ticksuffix=" %", range=[50, 100])
    show(fig, 400)
    st.caption(
        f"Le modèle est réglé à {percent(results['threshold'])}. Une marque imitée est bloquée "
        "et une adresse officielle acceptée quel que soit le seuil."
    )


# Ce qui circule ---------------------------------------------------------------------------


def ranking(rows: list[dict[str, Any]], color: str = INK) -> None:
    table = pd.DataFrame(rows).set_index("name")["links"]
    bars(table, [number(value) for value in table], color, 34 * len(table) + 15)


def trends_page() -> None:
    results = load_results()
    total = results["phishing_links"]
    free = results["free_hosting"] / total
    home = next(row for row in results["pages"] if row["name"] == "Page d'accueil")
    st.title(f"Un lien de phishing sur {number(1 / free)} est hébergé gratuitement")
    st.write(
        f"{number(total)} liens de phishing collectés de septembre à novembre 2025, sur "
        f"{number(results['phishing_sites'])} sites différents."
    )
    facts(
        (percent(free), "chez un hébergeur gratuit"),
        (percent(results["hosting"][0]["links"] / total), "sur un seul service, pages.dev"),
        (percent(home["links"] / total), "mènent à une page d'accueil, sans rien après le site"),
        (
            f"{total / results['phishing_sites']:.1f}".replace(".", ","),
            "lien par site : les fraudeurs en changent sans cesse",
        ),
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.header("Hébergeurs gratuits utilisés")
        ranking(results["hosting"])
    with right:
        st.header("Marques imitées dans le nom du site")
        ranking(results["brands"], RED)
        st.caption("Parmi les 20 marques suivies par l'outil.")

    st.header("Les fins d'adresse que le filtre rate le plus")
    endings = pd.DataFrame(results["endings"]).set_index("name")
    missed = (endings["links"] * (1 - endings["caught"])).sort_values(ascending=False)
    st.write("Pour les dix fins d'adresse les plus utilisées : liens bloqués et liens manqués.")
    order = endings.loc[missed.index]
    fig = go.Figure()
    for name, values, color in (
        ("bloqués", order["links"] * order["caught"], GREY),
        ("manqués", missed, RED),
    ):
        fig.add_bar(
            y=order.index,
            x=values,
            orientation="h",
            marker_color=color,
            customdata=[number(value) for value in values],
            hovertemplate="%{y} : %{customdata} " + name + "<extra></extra>",
        )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    st.html(
        f'<span style="color:{GREY}">■</span> bloqués &emsp;'
        f'<span style="color:{RED}">■</span> manqués'
    )
    show(fig, 380, barmode="stack", bargap=0.35)
    st.caption(
        "Un .com ou un .de ressemble à n'importe quel site. Un .cfd ou un .top se repère mieux."
    )


# Fiabilité --------------------------------------------------------------------------------


def reliability_page() -> None:
    results = load_results()
    st.title(f"{percent(results['caught'])} du phishing récent est bloqué")
    st.write(
        f"Test sur {number(results['test_links'])} liens collectés après ceux de l'entraînement, "
        f"venant de {number(results['test_sites'])} sites que le modèle n'a jamais vus."
    )
    facts(
        (percent(results["caught"]), "du phishing bloqué"),
        (percent(results["caught_or_doubtful"]), "en comptant les adresses douteuses"),
        (percent(results["false_alarms"], 1), "des liens sains bloqués à tort"),
    )

    st.header("Réentraîner sur des liens récents a tout changé")
    left, right = st.columns(2, gap="large")
    names = ["Liens de 2024 et 2025", "Liens de 2020 et avant"]
    with left:
        st.markdown("**Phishing bloqué**")
        caught = pd.Series([results["caught"], 0.66], index=names)
        bars(caught, [percent(value) for value in caught], [RED, GREY], 120)
    with right:
        st.markdown("**Liens sains bloqués à tort**")
        wrong = pd.Series([results["false_alarms"], 0.158], index=names)
        bars(wrong, [percent(value, 1) for value in wrong], [RED, GREY], 120)
    st.caption("Les deux versions du modèle, sur les mêmes liens de test.")

    st.header("Mois par mois")
    rows = []
    for kind, column in (("months", "Phishing bloqué"), ("months_healthy", "Sains bloqués")):
        for row in results[kind]:
            rows.append((row["name"], column, f"{percent(row['caught'], 1)}", row["links"]))
    table = pd.DataFrame(rows, columns=["month", "column", "rate", "links"]).sort_values("month")
    wide = table.pivot(index="month", columns="column", values=["rate", "links"])
    st.table(
        pd.DataFrame(
            {
                "Phishing bloqué": wide["rate"]["Phishing bloqué"],
                "Liens de phishing": wide["links"]["Phishing bloqué"],
                "Sains bloqués à tort": wide["rate"]["Sains bloqués"],
                "Liens sains": wide["links"]["Sains bloqués"],
            }
        )
        .rename(index=lambda month: MONTHS[month[-2:]])
        .rename_axis("2025")
        .map(lambda v: number(v) if isinstance(v, int | float) and v == v else v)
        .fillna("aucun")
    )

    st.header("Ce que l'outil ne voit pas")
    st.write(
        "Il lit seulement l'adresse : ni le contenu de la page, ni l'âge du site, ni la "
        "destination d'un lien raccourci. Il bloque aussi "
        f"{percent(results['free_hosting_false_alarms'])} des sites honnêtes hébergés "
        f"gratuitement ({number(results['free_hosting_healthy'])} dans le test)."
    )
    st.caption("Données : PhreshPhish, Dalton et al. (2025), CC BY 4.0.")


PAGES = [
    st.Page(link_page, title="Vérifier un lien", default=True),
    st.Page(list_page, title="Vérifier une liste", url_path="liste"),
    st.Page(threshold_page, title="Régler l'alerte", url_path="seuil"),
    st.Page(trends_page, title="Ce qui circule", url_path="tendances"),
    st.Page(reliability_page, title="Fiabilité", url_path="fiabilite"),
]


def main() -> None:
    st.set_page_config(page_title="Détection de phishing", page_icon="🎣", layout="wide")
    st.html(STYLE)
    # Réaffecter garde le lien saisi d'une page à l'autre.
    if "url" in st.session_state:
        st.session_state["url"] = st.session_state["url"]
    st.navigation(PAGES, position="top").run()


main()
