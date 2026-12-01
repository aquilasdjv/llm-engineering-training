"""Adaptateurs de génération pour les fournisseurs de modèles de langage."""

import json
import logging
import os
from time import perf_counter
from typing import Iterator, Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI

from app.services.scraper import fetch_website_contents, fetch_website_links

logger = logging.getLogger(__name__)

# Longueur maximale du contenu de pages injecté dans le prompt de la brochure.
# 5 000 caractères est très court : augmentez-la si votre modèle le permet.
MAX_PROMPT_CHARS = 5_000

SUMMARY_SYSTEM_PROMPT = (
    "Vous êtes un assistant professionnel qui analyse un site Web et renvoie "
    "un résultat adapté aux besoins de l'utilisateur en fonction de son profil."
)

# Attention : la clé JSON ("links") doit être identique à celle lue dans le code.
LINKS_SYSTEM_PROMPT = """
Vous recevez une liste de liens trouvés sur une page Web.
Décidez lesquels sont les plus pertinents pour une brochure sur l'entreprise :
page À propos, page Entreprise, pages Carrières/Emplois, etc.
Répondez en JSON, sur le modèle de cet exemple :

{
    "links": [
        {"type": "page à propos", "url": "https://full.url/goes/here/about"},
        {"type": "page carrières", "url": "https://another.full.url/careers"}
    ]
}
"""

BROCHURE_SYSTEM_PROMPT = """
Vous êtes un assistant qui analyse le contenu de plusieurs pages pertinentes
d'un site Web d'entreprise et crée une courte brochure sur l'entreprise pour
les clients potentiels, les investisseurs et les recrues.
Répondez en Markdown, sans blocs de code.
Incluez des détails sur la culture de l'entreprise, les clients et les
carrières/emplois si vous disposez des informations.
"""


class LLMService:
    """Sélectionne un fournisseur LLM et normalise ses résultats.

    Le fournisseur et le modèle sont lus dans ``LLM_PROVIDER`` et ``LLM_MODEL``.
    Le mode ``mock`` (``LLM_MOCK=true`` ou ``LLM_PROVIDER=mock``) permet de
    tester l'API sans service externe.

    Variables d'environnement optionnelles :
        LLM_REASONING_EFFORT: transmis au modèle s'il est défini. Ne le définissez
            que pour les modèles de raisonnement, sinon l'API renvoie une erreur.
    """

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None):
        """Charge la configuration depuis l'environnement.

        Args:
            provider: ``openai``, ``ollama``, ``gemini`` ou ``mock``
                (par défaut : ``LLM_PROVIDER``, sinon ``openai``).
            model: nom du modèle (par défaut : ``LLM_MODEL``, sinon ``gpt-4``).
        """
        load_dotenv(override=True)
        self.provider = provider or os.environ.get("LLM_PROVIDER", "openai")
        self.model = model or os.environ.get("LLM_MODEL", "gpt-4")
        self.reasoning_effort = os.environ.get("LLM_REASONING_EFFORT")
        self.mock = (
            self.provider == "mock"
            or os.environ.get("LLM_MOCK", "false").lower() == "true"
        )
        self.client: Optional[OpenAI] = None  # créé à la première utilisation

        if self.mock:
            logger.info("Mode mock activé : aucune requête externe ne sera effectuée.")

    # ------------------------------------------------------------------
    # Gestion du client
    # ------------------------------------------------------------------

    def _get_client(self) -> OpenAI:
        """Renvoie le client du fournisseur, en le créant au premier appel.

        Raises:
            ValueError: si le fournisseur n'est pas supporté.
        """
        if self.client is not None:
            return self.client  # déjà initialisé : on évite de le recréer

        # Ollama, OpenAI et Gemini exposent tous une API compatible OpenAI :
        # seuls l'URL de base et la clé changent.
        if self.provider == "ollama":
            config = {
                "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                "api_key": os.getenv("OLLAMA_API_KEY", "ollama"),
            }
        elif self.provider == "openai":
            config = {"api_key": os.getenv("OPENAI_API_KEY")}
        elif self.provider == "gemini":
            config = {
                "base_url": os.getenv(
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta/openai/",
                ),
                "api_key": os.getenv("GEMINI_API_KEY"),
            }
        else:
            raise ValueError(f"Fournisseur LLM non supporté: {self.provider}")

        self.client = OpenAI(timeout=120.0, **config)
        return self.client

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: Optional[int] = None,
        **kwargs,
    ):
        """Envoie une requête de chat au fournisseur (point d'entrée unique).

        Args:
            system_prompt: instructions de rôle du modèle.
            user_prompt: message de l'utilisateur.
            max_tokens: nombre maximal de tokens générés (facultatif).
            **kwargs: options supplémentaires (``stream``, ``response_format``...).

        Returns:
            La réponse brute de l'API (ou un flux si ``stream=True``).
        """
        params = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **kwargs,
        )
        if max_tokens is not None:
            params["max_tokens"] = max_tokens
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort

        return self._get_client().chat.completions.create(**params)

    # ------------------------------------------------------------------
    # Résumé
    # ------------------------------------------------------------------

    def summarize(self, prompt: str, max_tokens: int = 150) -> str:
        """Génère un résumé du texte fourni avec le fournisseur sélectionné.

        Args:
            prompt: texte à résumer.
            max_tokens: longueur maximale de la réponse.

        Returns:
            Le résumé généré (chaîne vide de contenu si le modèle ne répond rien).
        """
        if self.mock:
            return "Résumé simulé pour le prompt fourni."

        start = perf_counter()
        response = self._chat(SUMMARY_SYSTEM_PROMPT, prompt, max_tokens=max_tokens)
        summary = (response.choices[0].message.content or "").strip()
        logger.info("Temps de génération: %.2f secondes", perf_counter() - start)
        return summary

    def display_summary(self, prompt: str, max_tokens: int = 150) -> None:
        """Affiche le résumé dans un notebook Jupyter (affichage Markdown)."""
        _display_markdown(f"**Résumé généré:**\n\n{self.summarize(prompt, max_tokens)}")

    # ------------------------------------------------------------------
    # Sélection des liens pertinents
    # ------------------------------------------------------------------

    def get_links_user_prompt(self, url: str) -> str:
        """Construit le prompt listant les liens d'un site à filtrer.

        Args:
            url: URL de la page d'accueil de l'entreprise.

        Returns:
            Le prompt utilisateur contenant les instructions et la liste des liens.
        """
        links = fetch_website_links(url)
        return (
            f"Voici la liste des liens sur le site {url}.\n"
            "Décidez lesquels sont pertinents pour une brochure sur l'entreprise "
            "et répondez avec l'URL https complète, au format JSON.\n"
            "N'incluez pas les conditions d'utilisation, la confidentialité ni "
            "les liens de courrier électronique.\n\n"
            "Liens :\n" + "\n".join(links)
        )

    def select_relevant_links(self, url: str) -> dict:
        """Demande au modèle quels liens du site sont utiles pour une brochure.

        Args:
            url: URL de la page d'accueil de l'entreprise.

        Returns:
            Un dictionnaire ``{"links": [{"type": ..., "url": ...}, ...]}``.
            La liste est vide en mode mock ou si la réponse n'est pas du JSON valide.
        """
        if self.mock:
            return {"links": []}

        response = self._chat(
            LINKS_SYSTEM_PROMPT,
            self.get_links_user_prompt(url),
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        answer = (response.choices[0].message.content or "").strip()
        try:
            data = json.loads(answer)
        except json.JSONDecodeError:
            logger.warning("Réponse JSON invalide pour les liens: %r", answer)
            return {"links": []}

        # On ne garde que les entrées bien formées (clé "url" présente)
        data["links"] = [
            link for link in data.get("links", []) if isinstance(link, dict) and link.get("url")
        ]
        return data

    # ------------------------------------------------------------------
    # Brochure
    # ------------------------------------------------------------------

    def fetch_page_and_all_relevant_links(self, url: str) -> str:
        """Assemble le contenu de la page d'accueil et des pages jugées pertinentes.

        Une page secondaire inaccessible est ignorée (avertissement dans les logs)
        sans faire échouer toute la génération.

        Args:
            url: URL de la page d'accueil de l'entreprise.

        Returns:
            Un texte Markdown regroupant la page d'accueil puis chaque lien.
        """
        parts = [f"## Landing Page:\n\n{fetch_website_contents(url)}\n\n## Relevant Links:"]
        for link in self.select_relevant_links(url)["links"]:
            try:
                content = fetch_website_contents(link["url"])
            except requests.RequestException as exc:
                logger.warning("Lien ignoré (%s): %s", link["url"], exc)
                continue
            parts.append(f"### Link: {link.get('type', 'autre')}\n{content}")
        return "\n\n".join(parts)

    def get_brochure_user_prompt(self, company_name: str, url: str) -> str:
        """Construit le prompt utilisateur de génération de la brochure.

        Seul le contenu des pages est tronqué à ``MAX_PROMPT_CHARS`` : les
        instructions, placées en tête, restent toujours complètes.

        Args:
            company_name: nom de l'entreprise.
            url: URL de la page d'accueil de l'entreprise.
        """
        intro = (
            f"Vous recherchez une entreprise appelée : {company_name}.\n"
            "Voici le contenu de sa page d'accueil et d'autres pages pertinentes ; "
            "utilisez ces informations pour créer une courte brochure de "
            "l'entreprise en Markdown, sans blocs de code.\n\n"
        )
        return intro + self.fetch_page_and_all_relevant_links(url)[:MAX_PROMPT_CHARS]

    def create_brochure(self, company_name: str, url: str) -> str:
        """Génère la brochure d'une entreprise et la renvoie en Markdown.

        Args:
            company_name: nom de l'entreprise.
            url: URL de la page d'accueil de l'entreprise.
        """
        if self.mock:
            return f"# Brochure simulée pour {company_name}"
        response = self._chat(
            BROCHURE_SYSTEM_PROMPT, self.get_brochure_user_prompt(company_name, url)
        )
        return response.choices[0].message.content or ""

    def generate_brochure_with_summary(self, company_name: str, url: str) -> tuple[str, str]:
        """Génère une brochure et un résumé de cette brochure."""
        brochure = self.create_brochure(company_name, url)
        summary = self.summarize(brochure)
        return brochure, summary

    def stream_brochure(self, company_name: str, url: str) -> Iterator[str]:
        """Génère la brochure en flux : renvoie les fragments de texte au fil de l'eau.

        Utilisable directement dans une API (``StreamingResponse`` de FastAPI,
        par exemple) comme dans un notebook.

        Args:
            company_name: nom de l'entreprise.
            url: URL de la page d'accueil de l'entreprise.

        Yields:
            Les morceaux de texte successifs de la brochure.
        """
        if self.mock:
            yield f"# Brochure simulée pour {company_name}"
            return
        stream = self._chat(
            BROCHURE_SYSTEM_PROMPT,
            self.get_brochure_user_prompt(company_name, url),
            stream=True,
        )
        for chunk in stream:
            # Certains fragments (le dernier notamment) n'ont pas de contenu
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    def display_brochure(self, company_name: str, url: str, stream: bool = True) -> None:
        """Affiche la brochure dans un notebook Jupyter.

        Args:
            company_name: nom de l'entreprise.
            url: URL de la page d'accueil de l'entreprise.
            stream: si vrai, l'affichage se met à jour au fil de la génération.
        """
        if not stream:
            _display_markdown(self.create_brochure(company_name, url))
            return

        from IPython.display import Markdown, display, update_display

        handle = display(Markdown(""), display_id=True)
        text = ""
        for fragment in self.stream_brochure(company_name, url):
            text += fragment
            update_display(Markdown(text), display_id=handle.display_id)


def _display_markdown(text: str) -> None:
    """Affiche du Markdown dans Jupyter, ou du texte brut hors notebook.

    IPython est importé ici et non en tête de fichier : le service reste ainsi
    utilisable (et déployable) sans IPython.
    """
    try:
        from IPython.display import Markdown, display

        display(Markdown(text))
    except ImportError:
        print(text)