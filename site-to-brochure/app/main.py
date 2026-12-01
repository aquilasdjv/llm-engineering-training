"""API FastAPI « Site to Brochure » : génère brochures et résumés avec un LLM."""

import logging
from contextlib import contextmanager
from functools import lru_cache
from itertools import chain
from typing import Iterator

import requests
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, HttpUrl

from app.services.llm import LLMService

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Site to Brochure",
    description="Service qui génère une brochure à partir d'un site Web grâce à un modèle de langage.",
    version="1.0.0",
)


# ----------------------------------------------------------------------
# Dépendances
# ----------------------------------------------------------------------


@lru_cache
def get_llm_service() -> LLMService:
    """Fournit l'instance unique de ``LLMService`` (créée au premier appel).

    Passer par une dépendance plutôt que par une variable globale évite de
    configurer le service dès l'import du module et permet de le remplacer
    dans les tests avec ``app.dependency_overrides``.
    """
    return LLMService()


@contextmanager
def service_errors(action: str) -> Iterator[None]:
    """Convertit les exceptions du service en erreurs HTTP propres.

    Le détail technique est écrit dans les logs mais jamais renvoyé au client :
    un message d'exception peut contenir des informations internes sensibles.

    Args:
        action: description de l'opération, utilisée dans les logs.

    Raises:
        HTTPException: 502 si le site cible ou le fournisseur LLM échoue,
            500 pour toute autre erreur.
    """
    try:
        yield
    except HTTPException:
        raise
    except requests.RequestException as exc:
        logger.warning("Site inaccessible pendant %s: %s", action, exc)
        raise HTTPException(
            status_code=502, detail="Impossible de récupérer le contenu du site demandé."
        ) from exc
    except OpenAIError as exc:
        logger.exception("Erreur du fournisseur LLM pendant %s", action)
        raise HTTPException(
            status_code=502, detail="Le fournisseur de modèle de langage a renvoyé une erreur."
        ) from exc
    except Exception as exc:
        logger.exception("Erreur inattendue pendant %s", action)
        raise HTTPException(status_code=500, detail="Erreur interne du serveur.") from exc


# ----------------------------------------------------------------------
# Modèles de requête et de réponse
# ----------------------------------------------------------------------


class BrochureRequest(BaseModel):
    """Corps des requêtes de génération de brochure."""

    # Retire les espaces autour des chaînes : "   " est alors refusé par min_length
    model_config = ConfigDict(str_strip_whitespace=True)

    url: HttpUrl = Field(
        ...,
        examples=["https://example.com"],
        description="URL du site Web à partir duquel générer la brochure.",
    )
    company_name: str = Field(
        "Company Name",
        min_length=1,
        max_length=200,
        examples=["Example Company"],
        description="Nom de l'entreprise pour la brochure.",
    )


class SummaryRequest(BaseModel):
    """Corps de la requête de résumé de texte."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text_for_summary: str = Field(
        ...,
        min_length=1,
        max_length=20_000,
        examples=["Ceci est le texte à résumer."],
        description="Texte à résumer.",
    )


class BrochureResponse(BaseModel):
    brochure: str


class BrochureSummaryResponse(BaseModel):
    brochure: str
    summary: str


class SummaryResponse(BaseModel):
    summary: str


# ----------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------
# Les endpoints sont déclarés avec ``def`` (et non ``async def``) : les appels
# au LLM et à requests sont bloquants, FastAPI les exécute donc dans un pool
# de threads au lieu de figer la boucle d'événements.


@app.get("/health", summary="Health Check", description="Vérifie que le service fonctionne.")
def health_check() -> dict[str, str]:
    """Renvoie l'état du service."""
    return {"status": "healthy"}


@app.post(
    "/generate_brochure",
    response_model=BrochureResponse,
    summary="Generate Brochure",
    description="Génère une brochure complète à partir de l'URL d'un site Web.",
)
def generate_brochure(
    request: BrochureRequest, llm: LLMService = Depends(get_llm_service)
) -> BrochureResponse:
    """Génère la brochure d'une entreprise et la renvoie en Markdown."""
    url = str(request.url)
    with service_errors("la génération de la brochure"):
        brochure = llm.create_brochure(request.company_name, url)
    logger.info("Brochure générée pour %s", url)
    return BrochureResponse(brochure=brochure)


@app.post(
    "/generate_brochure/stream",
    response_class=StreamingResponse,
    summary="Generate Brochure (streaming)",
    description="Génère la brochure et l'envoie au fur et à mesure de sa génération (Markdown).",
)
def generate_brochure_stream(
    request: BrochureRequest, llm: LLMService = Depends(get_llm_service)
) -> StreamingResponse:
    """Génère la brochure en flux de texte Markdown."""
    url = str(request.url)
    with service_errors("la génération en flux de la brochure"):
        chunks = llm.stream_brochure(request.company_name, url)
        # On lit le premier fragment ici : la collecte des pages et l'appel au LLM
        # démarrent à ce moment, donc une erreur est encore renvoyée en HTTP propre.
        # Une fois le flux commencé, le statut 200 est déjà envoyé.
        first = next(chunks, "")
    logger.info("Flux de brochure démarré pour %s", url)
    return StreamingResponse(
        chain([first], chunks), media_type="text/markdown; charset=utf-8"
    )


@app.post(
    "/generate_brochure_with_summary",
    response_model=BrochureSummaryResponse,
    summary="Generate Brochure with Summary",
    description="Génère une brochure et son résumé à partir de l'URL d'un site Web.",
)
def generate_brochure_with_summary(
    request: BrochureRequest, llm: LLMService = Depends(get_llm_service)
) -> BrochureSummaryResponse:
    """Génère la brochure d'une entreprise, accompagnée d'un résumé."""
    url = str(request.url)
    with service_errors("la génération de la brochure et du résumé"):
        brochure, summary = llm.generate_brochure_with_summary(request.company_name, url)
    logger.info("Brochure et résumé générés pour %s", url)
    return BrochureSummaryResponse(brochure=brochure, summary=summary)


@app.post(
    "/generate_summary",
    response_model=SummaryResponse,
    summary="Generate Summary",
    description="Génère un résumé à partir d'un texte fourni.",
)
def generate_summary(
    request: SummaryRequest, llm: LLMService = Depends(get_llm_service)
) -> SummaryResponse:
    """Résume le texte fourni."""
    with service_errors("la génération du résumé"):
        summary = llm.summarize(request.text_for_summary)
    # On ne journalise que la taille : le texte peut être long ou confidentiel
    logger.info("Résumé généré (%d caractères en entrée)", len(request.text_for_summary))
    return SummaryResponse(summary=summary)