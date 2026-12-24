"""API : uvicorn src.api:app"""

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.model import PhishingModel

app = FastAPI(title="Détection de phishing")


class Link(BaseModel):
    url: str = Field(min_length=4, max_length=2048, examples=["http://paypal-verify.tk/confirm"])


class Answer(BaseModel):
    host: str
    label: str
    risk: float
    imitated_brand: str | None


@lru_cache
def load_model() -> PhishingModel:
    return PhishingModel.load()


@app.get("/health")
def health() -> dict[str, str]:
    load_model()
    return {"status": "ok"}


@app.post("/predict")
def predict(link: Link) -> Answer:
    try:
        verdict = load_model().check(link.url)
    except ValueError as error:
        raise HTTPException(422, "Ce n'est pas une adresse web.") from error
    return Answer(
        host=verdict.host,
        label=verdict.label,
        risk=round(verdict.risk, 4),
        imitated_brand=verdict.brand,
    )
