# Détection de phishing dans les liens

Un faux message de livraison, d'amende ou de banque contient presque toujours un lien. Ce projet lit l'adresse de ce lien, sans l'ouvrir, dit si elle ressemble à du phishing et montre quelles parties l'ont alerté.

**[Tester la démo](https://sallsou-nlp-phishing-detection.hf.space)**

## Résultats

Test sur 133 952 liens collectés entre septembre et décembre 2025, après ceux de l'entraînement, et venant de 90 740 sites que le modèle n'a jamais vus.

| | Phishing bloqué | Liens sains bloqués à tort |
| --- | --- | --- |
| Première version du projet (liens de 2020 et avant) | 66 % | 15,8 % |
| Version actuelle (liens de 2024 et 2025) | 85 % | 1,7 % |

La première version annonçait 95 % de réussite. Ce score venait de liens aussi anciens que ceux de l'entraînement, dont 69 % sur des sites déjà vus. Sur du phishing récent, elle manquait beaucoup de liens et classait impots.gouv.fr comme dangereux.

## Ce que montre l'application

| Page | Contenu |
| --- | --- |
| Vérifier un lien | verdict, risque, site réel et parties du lien qui ont alerté |
| Vérifier une liste | tous les liens d'un message ou d'un fichier, avec export CSV |
| Régler l'alerte | effet du seuil sur le phishing bloqué et les fausses alertes, selon votre volume |
| Ce qui circule | hébergeurs gratuits, marques imitées, fins d'adresse que le filtre rate |
| Fiabilité | résultats du test, mois par mois |

## Méthode

1. **Lire l'adresse comme un navigateur.** Dans `https://paypal.com@site.ru`, le vrai site est `site.ru`.
2. **Reconnaître les adresses officielles.** Une courte liste (`src/url.py`) accepte les sites connus et signale les imitations, par exemple `paypal-verify.tk`.
3. **Estimer le risque.** Une régression logistique apprend quels fragments de 2 à 5 lettres reviennent dans le phishing, séparément pour le nom du site et pour la suite de l'adresse.
4. **Choisir le seuil.** Il est réglé sur des sites mis de côté, pour bloquer à tort environ 1 % des liens sains.
5. **Expliquer.** Le modèle est une somme : l'effet de chaque fragment est réparti sur ses lettres, et le total redonne exactement le risque affiché.

### Limites

- L'outil lit seulement l'adresse. Un site piraté avec une adresse normale lui échappe.
- La destination d'un lien raccourci (bit.ly, QR code) est inconnue : l'outil le dit et ne tranche pas.
- Les liens d'entraînement s'arrêtent en septembre 2025. Les méthodes changent, il faut réentraîner le modèle de temps en temps.
- Le modèle se méfie des sites hébergés gratuitement (pages.dev, github.io) : sur les 126 liens sains de ce type dans le test, 63 % sont bloqués.
- Peu de sites français dans le test : 322 liens sains en `.fr`.

## Données

| | |
| --- | --- |
| Jeu | [PhreshPhish](https://huggingface.co/datasets/phreshphish/phreshphish), Dalton et al. (2025), [article](https://arxiv.org/abs/2507.10854) |
| Licence | CC BY 4.0, à utiliser pour la recherche contre le phishing |
| Version | `eca603e`, fixée dans `src/data.py` |
| Contenu | 666 315 pages, de juillet 2024 à décembre 2025 |
| Colonnes lues | `url`, `label`, `date` |

Aucun compte n'est nécessaire. Le jeu complet pèse 36 Go, mais `python -m src.data` ne lit que ces trois colonnes et écrit `data/links.parquet` (26 Mo) en moins d'une minute. Ce fichier contient de vrais liens dangereux : il n'est pas publié dans ce dépôt, et il ne faut pas les ouvrir.

Le script ajoute aussi la page d'accueil de chaque site sain. Dans le jeu, 45 % des liens de phishing sont des pages d'accueil, contre 7 % des liens sains, et le modèle se méfiait de toutes les adresses courtes.

## Lancer le projet

Python 3.11. Le modèle entraîné est dans le dépôt :

```bash
pip install -r requirements.txt
streamlit run app.py          # interface
uvicorn src.api:app           # API, documentation sur http://localhost:8000/docs
```

Pour tout refaire :

```bash
pip install -r requirements-dev.txt
python -m src.data            # télécharge et prépare les liens
python -m src.train           # entraîne, teste, écrit models/ et reports/ (2 à 4 minutes)
pytest
```

L'entraînement a été fait sur Kaggle, puis refait sur un ordinateur portable : les résultats diffèrent de moins de 0,1 point.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"url": "http://paypal-verify.tk/account/confirm"}'
```

| Fichier | Rôle |
| --- | --- |
| `app.py` | interface Streamlit |
| `src/url.py` | lecture des adresses, sites officiels, imitations |
| `src/data.py` | téléchargement et préparation des liens |
| `src/model.py` | modèle et explications |
| `src/train.py` | entraînement, puis test |
| `src/evaluate.py` | test seul, sans réentraîner (30 secondes) |
| `src/api.py` | API FastAPI |

Le code est sous licence [MIT](LICENSE).
