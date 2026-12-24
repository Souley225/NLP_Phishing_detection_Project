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

INK, MUTED, RED, BLUE = "#111111", "#6B6B6B", "#B3261E", "#2F6DB5"
EXAMPLES = {
    "Fausse connexion PayPal": "http://paypal-verify.tk/account/confirm",
    "Faux site des impôts": "https://impots-gouv.remboursement-info.com/connexion",
    "Vrai site des impôts": "https://www.impots.gouv.fr/accueil",
    "Article de presse": "https://www.lemonde.fr/international/",
}


@st.cache_resource
def load_model() -> PhishingModel:
    return PhishingModel.load()


@st.cache_data
def load_results() -> dict[str, Any]:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def percent(value: float, digits: int = 0) -> str:
    return f"{100 * value:.{digits}f} %".replace(".", ",")


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", "\u202f")


def bars(values: pd.Series, texts: list[str], colors: list[str], height: int) -> None:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=list(range(len(values))),
            orientation="h",
            text=texts,
            textposition="outside",
            cliponaxis=False,
            marker={"color": colors, "cornerradius": 4},
            customdata=values.index,
            hovertemplate="%{customdata} : %{text}<extra></extra>",
        )
    )
    low, high = min(values.min(), 0), max(values.max(), 0)
    margin = 0.2 * (high - low)
    fig.update_layout(
        height=height,
        margin={"l": 0, "r": 10, "t": 10, "b": 0},
        font={"size": 14, "color": INK},
        dragmode=False,
        bargap=0.35,
    )
    fig.update_xaxes(visible=False, range=[low - margin * (low < 0), high + margin * (high > 0)])
    fig.update_yaxes(
        autorange="reversed",
        showgrid=False,
        automargin=True,
        tickvals=list(range(len(values))),
        ticktext=[html.escape(str(name)) for name in values.index],
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def highlighted(verdict: Verdict) -> str:
    """Le lien, chaque lettre colorée selon son effet."""
    strongest = np.abs(verdict.weights).max() or 1
    letters = []
    for letter, weight in zip(verdict.host + verdict.rest, verdict.weights, strict=True):
        color = "179,38,30" if weight > 0 else "47,109,181"
        opacity = 0.45 * abs(weight) / strongest
        letters.append(
            f'<span style="background:rgba({color},{opacity:.2f})">{html.escape(letter)}</span>'
        )
    return (
        '<p style="font-family:monospace;font-size:1.15rem;overflow-wrap:anywhere">'
        f"{''.join(letters)}</p>"
    )


def parts(verdict: Verdict) -> pd.Series:
    """Effet de chaque mot du lien, les plus forts d'abord."""
    text = verdict.host + verdict.rest
    words = [
        (m.group(), verdict.weights[m.start() : m.end()].sum())
        for m in re.finditer(r"[^\W_]+", text)
    ]
    effects = pd.Series(dict(words), dtype=float).groupby(level=0).sum()
    return effects.sort_values(key=abs, ascending=False).head(6)


def render_verdict(verdict: Verdict) -> None:
    if verdict.label == "officiel":
        st.success(f"**Adresse officielle.** Le site {verdict.host} est dans la liste vérifiée.")
    elif verdict.label == "phishing":
        st.error(f"**Phishing probable.** N'ouvrez pas ce lien. Site réel : {verdict.host}")
    elif verdict.label == "raccourci":
        st.warning(
            f"**Lien raccourci.** {verdict.host} cache l'adresse d'arrivée. "
            "Ne l'ouvrez que si vous attendiez ce message."
        )
        return
    elif verdict.label == "douteux":
        st.warning(
            f"**Adresse douteuse.** Site réel : {verdict.host}. "
            "Passez par le site officiel plutôt que par ce lien."
        )
    else:
        st.info(
            f"**Rien à signaler dans l'adresse.** Site réel : {verdict.host}. "
            "Une adresse banale peut quand même cacher un site piégé."
        )
    if verdict.label != "officiel":
        st.metric("Risque estimé par le modèle", percent(verdict.risk))


def render_reasons(verdict: Verdict) -> None:
    if verdict.label == "officiel":
        st.write("Une adresse officielle est acceptée sans passer par le modèle.")
        return
    if verdict.label == "raccourci":
        st.write("Le modèle lit l'adresse affichée. Ici, elle ne dit rien du site d'arrivée.")
        return
    if verdict.brand:
        st.write(
            f"Le lien contient le nom « {verdict.brand} », mais le site **{verdict.host}** "
            "n'est pas une adresse officielle de cette marque."
        )
    st.write("En rouge, ce qui ressemble à du phishing. En bleu, ce qui rassure le modèle.")
    st.markdown(highlighted(verdict), unsafe_allow_html=True)
    effects = parts(verdict)
    st.markdown("**Les mots qui pèsent le plus**")
    colors = [RED if effect > 0 else BLUE for effect in effects]
    texts = ["alerte" if effect > 0 else "rassure" for effect in effects]
    bars(effects, texts, colors, 40 * len(effects) + 20)


def render_check() -> None:
    st.session_state.setdefault("url", next(iter(EXAMPLES.values())))
    with st.container(border=True):
        st.subheader("1. Vérifier un lien")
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
    with st.container(border=True):
        st.subheader("2. Comprendre le verdict")
        render_reasons(verdict)


def render_reliability() -> None:
    results = load_results()
    st.write(
        f"Test sur {number(results['test_links'])} liens collectés après ceux de l'entraînement, "
        f"venant de {number(results['test_sites'])} sites que le modèle n'a jamais vus."
    )
    left, right = st.columns(2)
    left.metric("Phishing bloqué", percent(results["caught"]))
    right.metric("Sites sains bloqués à tort", percent(results["false_alarms"], 1))
    st.write(
        f"En ajoutant les adresses signalées comme douteuses, l'outil repère "
        f"{percent(results['caught_or_doubtful'])} du phishing."
    )

    st.subheader("Pourquoi des liens récents")
    st.write(
        "La première version de ce projet avait appris sur des liens de 2020 et avant. Sur ces "
        "mêmes liens de test, elle repère 66 % du phishing et bloque à tort 16 % des sites sains. "
        "Les fraudeurs changent de méthode : pages hébergées chez des services connus, fausses "
        "livraisons, QR codes."
    )

    st.subheader("Ce que l'outil ne voit pas")
    st.write(
        "Il lit seulement l'adresse. Il ne connaît ni le contenu de la page, ni l'âge du site, "
        "ni la destination d'un lien raccourci comme bit.ly."
    )


def main() -> None:
    st.set_page_config(page_title="Détection de phishing", page_icon="🎣", layout="centered")
    st.title("Ce lien est-il dangereux\u00a0?")
    st.caption("L'adresse est analysée comme un texte. Le site n'est jamais ouvert.")
    check, reliability = st.tabs(["Vérifier un lien", "Fiabilité"])
    with check:
        render_check()
    with reliability:
        render_reliability()


main()
