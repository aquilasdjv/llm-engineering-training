# LLM Engineering Training

Ce dépôt regroupe des projets pratiques autour de l'ingénierie des modèles de
langage. Chaque projet est organisé dans son propre dossier et fournit ses
instructions d'installation et d'exécution.

## Projets

### [Site to Brochure](./site-to-brochure/README.md)

API FastAPI qui récupère et analyse le contenu d'un site Web avec BeautifulSoup,
puis utilise un fournisseur de modèles compatible avec l'API OpenAI pour
générer une brochure ou un résumé.

Fonctionnalités principales :

- Génération de brochures en Markdown, avec ou sans résumé.
- Génération en flux de la brochure.
- Résumé d'un texte fourni directement.
- Extraction du contenu et des liens de pages Web.
- Fournisseurs configurables : OpenAI, Gemini, Ollama ou mode simulé.

Consultez le [README du projet](./site-to-brochure/README.md) pour les prérequis,
la configuration, les endpoints et les instructions Docker.

## Démarrage rapide

Les commandes suivantes préparent et lancent `site-to-brochure` sous
PowerShell :

```powershell
cd site-to-brochure
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Créez ensuite un fichier `.env` dans `site-to-brochure` avec la configuration du
fournisseur LLM. Exemple pour OpenAI :

```dotenv
LLM_PROVIDER=openai
LLM_MODEL=gpt-4
OPENAI_API_KEY=replace-with-your-key
```

Lancez l'API :

```powershell
uvicorn app.main:app --reload
```

L'API est disponible à `http://localhost:8000` et sa documentation interactive
à `http://localhost:8000/docs`. Le fichier `.env` contient des paramètres
locaux et ne doit pas être partagé.

## Tests

Depuis le dossier `site-to-brochure`, lancez :

```powershell
python -m pytest -v
```

Les tests utilisent un faux service LLM et du HTML simulé : ils ne nécessitent
pas d'appels réseau vers un site Web ou un fournisseur de modèle.

## Structure du dépôt

```text
.
├── README.md
└── site-to-brochure/
    ├── app/
    │   ├── main.py
    │   └── services/
    │       ├── llm.py
    │       └── scraper.py
    ├── tests/
    ├── Dockerfile
    ├── compose.yaml
    ├── pytest.ini
    └── requirements.txt
```

## Auteur

Aquilas DJENONTIN
