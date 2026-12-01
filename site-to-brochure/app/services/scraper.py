"""Récupération et extraction du contenu utile de pages Web."""

from functools import lru_cache
from urllib.parse import urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"
    )
}

TIMEOUT = 10
MAX_CHARS = 2_000
IRRELEVANT_TAGS = ["script", "style", "img", "input", "noscript", "svg"]


@lru_cache(maxsize=32)
def _download(url: str) -> bytes:
    """Télécharge une page et met son contenu brut en cache par URL."""
    response = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    return response.content


def _parse(url: str) -> BeautifulSoup:
    """Télécharge ``url`` et renvoie le document HTML analysé."""
    return BeautifulSoup(_download(url), "html.parser")


def fetch_website_contents(url: str, max_chars: int = MAX_CHARS) -> str:
    """Renvoie le titre et le texte utile d'une page, limités à ``max_chars``."""
    soup = _parse(url)
    title = (soup.title.string or "").strip() if soup.title else ""
    title = title or "Aucun titre trouvé"

    if soup.body:
        for irrelevant in soup.body(IRRELEVANT_TAGS):
            irrelevant.decompose()
        text = soup.body.get_text(separator="\n", strip=True)
    else:
        text = ""

    return f"{title}\n\n{text}"[:max_chars]


def fetch_website_links(url: str) -> list[str]:
    """Renvoie les liens HTTP(S) absolus, uniques et dans leur ordre d'apparition."""
    soup = _parse(url)
    links: dict[str, None] = {}

    for anchor in soup.find_all("a", href=True):
        absolute, _ = urldefrag(urljoin(url, anchor["href"].strip()))
        if urlparse(absolute).scheme in ("http", "https"):
            links[absolute] = None

    return list(links)
