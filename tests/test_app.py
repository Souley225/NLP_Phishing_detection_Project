import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api import app as api


def open_page(name: str) -> AppTest:
    script = f"""
import runpy
import streamlit as st
st.navigation = lambda *_, **__: type("Page", (), {{"run": lambda self: None}})()
runpy.run_path("app.py")["{name}"]()
"""
    return AppTest.from_string(script, default_timeout=60).run()


@pytest.mark.parametrize("name", ["threshold_page", "trends_page", "reliability_page"])
def test_page_renders(name):
    page = open_page(name)
    assert not page.exception
    assert page.title


def test_page_shows_a_verdict_for_every_example():
    page = open_page("link_page")
    for button in range(len(page.button)):
        page.button[button].click().run()
        assert not page.exception
    for url in ("https://bit.ly/3x", "monsite.github.io", "https://<b>a</b>.fr/<script>"):
        page.text_input[0].set_value(url).run()
        assert not page.exception
    page.text_input[0].set_value("<b>pas un lien</b>").run()
    assert not page.exception
    assert page.warning


def test_list_page_counts_the_bad_links():
    page = open_page("list_page")
    assert page.header[0].value == "3 liens à bloquer sur 6"
    page.text_area[0].set_value("bonjour").run()
    assert page.warning


def test_api():
    client = TestClient(api)
    assert client.get("/health").json() == {"status": "ok"}
    answer = client.post("/predict", json={"url": "http://paypal-verify.tk/confirm"}).json()
    assert answer["label"] == "phishing"
    assert answer["imitated_brand"] == "paypal"
    assert client.post("/predict", json={"url": "bonjour"}).status_code == 422
