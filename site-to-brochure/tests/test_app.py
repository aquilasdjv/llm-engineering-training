"""Tests de l'API « Site to Brochure » et de ses services.

Le vrai LLM n'est jamais appelé : l'API reçoit un faux service via
``app.dependency_overrides`` et ``LLMService`` est testé en mode mock.

Lancer depuis la racine du projet :  pytest -v
(ajoutez ``pythonpath = .`` dans pytest.ini si ``import app`` échoue)
"""

from unittest.mock import MagicMock

import pytest
import requests
from fastapi.testclient import TestClient
from openai import OpenAIError

from app.main import app, get_llm_service
from app.services import scraper
from app.services.llm import LLMService

BROCHURE_PAYLOAD = {"url": "https://example.com", "company_name": "Acme"}


@pytest.fixture
def fake_llm() -> MagicMock:
    """Faux service LLM : ``spec`` garantit que seules de vraies méthodes existent."""
    return MagicMock(spec=LLMService)


@pytest.fixture
def client(fake_llm: MagicMock):
    """Client de test dont le service LLM est remplacé par ``fake_llm``."""
    app.dependency_overrides[get_llm_service] = lambda: fake_llm
    yield TestClient(app)
    app.dependency_overrides.clear()  # évite les fuites entre les tests


# ----------------------------------------------------------------------
# Santé
# ----------------------------------------------------------------------


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


# ----------------------------------------------------------------------
# /generate_brochure
# ----------------------------------------------------------------------


def test_generate_brochure_ok(client, fake_llm):
    fake_llm.create_brochure.return_value = "# Acme"

    response = client.post("/generate_brochure", json=BROCHURE_PAYLOAD)

    assert response.status_code == 200
    assert response.json() == {"brochure": "# Acme"}
    fake_llm.create_brochure.assert_called_once_with("Acme", "https://example.com/")


@pytest.mark.parametrize(
    "payload",
    [
        {},  # url manquante
        {"url": "pas-une-url", "company_name": "Acme"},
        {"url": "ftp://example.com", "company_name": "Acme"},  # schéma refusé
        {"url": "https://example.com", "company_name": "   "},  # nom vide
    ],
)
def test_generate_brochure_invalid_payload(client, fake_llm, payload):
    response = client.post("/generate_brochure", json=payload)

    assert response.status_code == 422
    fake_llm.create_brochure.assert_not_called()  # rien ne part vers le LLM


def test_generate_brochure_site_unreachable_returns_502(client, fake_llm):
    fake_llm.create_brochure.side_effect = requests.ConnectionError("dns")

    response = client.post("/generate_brochure", json=BROCHURE_PAYLOAD)

    assert response.status_code == 502


def test_generate_brochure_llm_error_returns_502(client, fake_llm):
    fake_llm.create_brochure.side_effect = OpenAIError("quota dépassé")

    response = client.post("/generate_brochure", json=BROCHURE_PAYLOAD)

    assert response.status_code == 502


def test_unexpected_error_does_not_leak_details(client, fake_llm):
    fake_llm.create_brochure.side_effect = RuntimeError("clé secrète sk-123")

    response = client.post("/generate_brochure", json=BROCHURE_PAYLOAD)

    assert response.status_code == 500
    assert "sk-123" not in response.text


# ----------------------------------------------------------------------
# /generate_brochure/stream
# ----------------------------------------------------------------------


def test_generate_brochure_stream_ok(client, fake_llm):
    fake_llm.stream_brochure.return_value = iter(["# Ac", "me\n", "Bienvenue"])

    response = client.post("/generate_brochure/stream", json=BROCHURE_PAYLOAD)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.text == "# Acme\nBienvenue"


def test_generate_brochure_stream_error_before_first_chunk(client, fake_llm):
    def failing_stream():
        raise requests.Timeout("trop lent")
        yield  # fait de la fonction un générateur

    fake_llm.stream_brochure.return_value = failing_stream()

    response = client.post("/generate_brochure/stream", json=BROCHURE_PAYLOAD)

    assert response.status_code == 502


# ----------------------------------------------------------------------
# /generate_brochure_with_summary
# ----------------------------------------------------------------------


def test_generate_brochure_with_summary_ok(client, fake_llm):
    fake_llm.generate_brochure_with_summary.return_value = ("# Acme", "Résumé court")

    response = client.post("/generate_brochure_with_summary", json=BROCHURE_PAYLOAD)

    assert response.status_code == 200
    assert response.json() == {"brochure": "# Acme", "summary": "Résumé court"}


# ----------------------------------------------------------------------
# /generate_summary
# ----------------------------------------------------------------------


def test_generate_summary_ok(client, fake_llm):
    fake_llm.summarize.return_value = "Court résumé"

    response = client.post("/generate_summary", json={"text_for_summary": "Un long texte."})

    assert response.status_code == 200
    assert response.json() == {"summary": "Court résumé"}
    fake_llm.summarize.assert_called_once_with("Un long texte.")


@pytest.mark.parametrize("text", ["", "   ", "x" * 20_001])
def test_generate_summary_invalid_text(client, fake_llm, text):
    response = client.post("/generate_summary", json={"text_for_summary": text})

    assert response.status_code == 422
    fake_llm.summarize.assert_not_called()


# ----------------------------------------------------------------------
# LLMService en mode mock (aucun appel réseau)
# ----------------------------------------------------------------------


@pytest.fixture
def mock_service() -> LLMService:
    return LLMService(provider="mock")


def test_service_mock_summarize(mock_service):
    assert "simulé" in mock_service.summarize("texte")


def test_service_mock_create_brochure(mock_service):
    assert "Acme" in mock_service.create_brochure("Acme", "https://example.com")


def test_service_mock_stream_brochure(mock_service):
    assert "Acme" in "".join(mock_service.stream_brochure("Acme", "https://example.com"))


def test_service_mock_brochure_with_summary(mock_service):
    brochure, summary = mock_service.generate_brochure_with_summary("Acme", "https://example.com")
    assert "Acme" in brochure
    assert summary


def test_service_unsupported_provider():
    with pytest.raises(ValueError):
        LLMService(provider="inconnu")._get_client()


# ----------------------------------------------------------------------
# Extraction HTML : le téléchargement est remplacé par du HTML fixe
# ----------------------------------------------------------------------


def test_fetch_website_links_resolves_and_filters(monkeypatch):
    html = b"""
    <html><body>
      <a href="/about">A propos</a>
      <a href="/about#equipe">Doublon avec ancre</a>
      <a href="https://autre.com/careers">Carrieres</a>
      <a href="mailto:contact@example.com">Mail</a>
      <a href="javascript:void(0)">JS</a>
      <a>Sans href</a>
    </body></html>
    """
    monkeypatch.setattr(scraper, "_download", lambda url: html)

    links = scraper.fetch_website_links("https://example.com")

    assert links == ["https://example.com/about", "https://autre.com/careers"]


def test_fetch_website_contents_truncates_and_cleans(monkeypatch):
    html = b"<html><head><title>Acme</title></head><body><script>x()</script><p>Bonjour</p></body></html>"
    monkeypatch.setattr(scraper, "_download", lambda url: html)

    content = scraper.fetch_website_contents("https://example.com", max_chars=15)

    assert content == "Acme\n\nBonjour"
    assert "x()" not in content