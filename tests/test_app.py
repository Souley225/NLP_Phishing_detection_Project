from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api import app as api


def test_page_shows_a_verdict_for_every_example():
    page = AppTest.from_file("../app.py", default_timeout=60).run()
    for button in range(len(page.button)):
        page.button[button].click().run()
        assert not page.exception
    page.text_input[0].set_value("<b>pas un lien</b>").run()
    assert not page.exception
    assert page.warning


def test_api():
    client = TestClient(api)
    assert client.get("/health").json() == {"status": "ok"}
    answer = client.post("/predict", json={"url": "http://paypal-verify.tk/confirm"}).json()
    assert answer["label"] == "phishing"
    assert answer["imitated_brand"] == "paypal"
    assert client.post("/predict", json={"url": "bonjour"}).status_code == 422
