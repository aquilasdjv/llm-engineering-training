# Site to Brochure

API FastAPI qui récupère le contenu d'un site Web et utilise un modèle de
langage pour produire une brochure ou un résumé. Le HTML est analysé avec
BeautifulSoup dans le service dédié `app/services/scraper.py`.

## Prérequis

- Python 3.10 ou plus récent
- Une clé API d'un fournisseur compatible OpenAI, ou un serveur Ollama local

## Installation

Depuis le dossier `site-to-brochure` :

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Configurer les variables nécessaires dans un fichier `.env` :

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=gpt-4
OPENAI_API_KEY=replace-with-your-key
```

Fournisseurs pris en charge :

- `openai` : définir `OPENAI_API_KEY`.
- `gemini` : définir `GEMINI_API_KEY`; `GEMINI_BASE_URL` est facultatif.
- `ollama` : définir `OLLAMA_BASE_URL` et `OLLAMA_API_KEY` si nécessaire.
- `mock` : active des réponses simulées sans appel à un fournisseur.

Les variables `LLM_MODEL` et `LLM_REASONING_EFFORT` sont facultatives.
N'utiliser `LLM_REASONING_EFFORT` qu'avec un modèle qui prend en charge ce
paramètre.

## Lancer l'API

```powershell
uvicorn app.main:app --reload
```

L'API est disponible à `http://localhost:8000`. La documentation interactive
se trouve à `http://localhost:8000/docs`; le point de contrôle est
`GET /health`.

## Endpoints

- `POST /generate_brochure` : génère une brochure en Markdown à partir d'une URL
  et du nom de l'entreprise.
- `POST /generate_brochure/stream` : renvoie la brochure progressivement.
- `POST /generate_brochure_with_summary` : renvoie une brochure et son résumé.
- `POST /generate_summary` : résume le champ `text_for_summary` fourni.

Exemple de requête :

```json
{
  "url": "https://example.com",
  "company_name": "Example Company"
}
```

Le service de scraping récupère chaque page avec un délai maximal, retire les
éléments non pertinents, limite la taille du contenu et conserve uniquement les
liens Web absolus.

## Tests

```powershell
python -m pytest -v
```

Les tests remplacent le service LLM et simulent le HTML; ils ne nécessitent
aucun appel réseau vers un site ou un fournisseur de modèle.

## Docker

Créer le fichier `.env` comme indiqué ci-dessus, puis lancer depuis ce dossier :

```powershell
docker compose up --build
```

L'API sera disponible sur le port `8000`.

## Auteur

Aquilas DJENONTIN
