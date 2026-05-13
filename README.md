# CourseCompass

AI-powered self-learning course recommendation system built with Streamlit, hybrid recommendation models, and learner profile personalization.

## Overview

CourseCompass helps learners discover courses that match their goals, skill level, budget, and learning preferences. The project combines content-based ranking, collaborative filtering, hybrid scoring, feedback collection, learning path generation, and model observability into a Streamlit application.

## Features

- Personalized course recommendations based on learner profile data.
- Hybrid recommendation pipeline with content-based, collaborative, ranking, and bandit components.
- AI assistant utilities for learner guidance and course exploration.
- Learning path and dashboard pages for user progress.
- SQLite schema and seed scripts for local development.
- Evaluation and observability modules for recommendation quality tracking.

## Project Structure

```text
.
|-- main.py                  # Streamlit application entry point
|-- pages/                   # Streamlit multipage views
|-- models/                  # Recommendation, ranking, evaluation, and explainability logic
|-- recommender/             # Core recommender implementations
|-- utils/                   # Auth, data loading, AI agent, feedback, and profile helpers
|-- database/                # Database schema and setup scripts
|-- scripts/                 # Dataset generation, ingestion, training, and utility scripts
|-- data/raw/                # Source datasets used by the project
|-- assets/                  # UI images and branding assets
|-- notebooks/               # Exploration, feature engineering, and evaluation notebooks
|-- requirements.txt         # Python dependencies
```

## Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file for API keys and other private configuration. Do not commit this file.

## Run the App

```bash
streamlit run main.py
```

The app is configured to run on port `8501`.

## Data and Generated Artifacts

The repository is prepared to keep source code, notebooks, raw sample datasets, schema files, and branding assets under version control. Private or generated artifacts are intentionally ignored, including:

- `.env` files
- Python bytecode caches
- logs
- local SQLite database files
- trained `.joblib`/`.pkl` artifacts
- generated FAISS indexes and processed mappings

Regenerate ignored artifacts locally with the scripts in `scripts/` when needed.

## Validation

Useful checks while developing:

```bash
python test_profile_saving.py
python test_api_keys.py
python scripts/test_recommender.py
```
