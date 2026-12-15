FROM python:3.12-slim

LABEL maintainer="prenom.nom@esprit.tn"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/classifier.joblib

WORKDIR /app

# Dépendances d'abord : cette couche est mise en cache tant que le fichier ne change pas
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# Code + modèle (artefact produit par le pipeline Prefect)
COPY app.py .
COPY static ./static
COPY classifier.joblib .

# Utilisateur non-root
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
