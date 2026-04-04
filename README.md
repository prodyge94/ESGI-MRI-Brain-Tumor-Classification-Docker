# Brain Tumor MRI Classification

Projet de classification d'IRM cérébrales avec:
- préparation de données Spark
- entraînement TensorFlow
- orchestration via API + workers
- stockage objet MinIO
- métadonnées et file de jobs dans PostgreSQL
- interface Streamlit pour les jobs et la prédiction image

## Exécution

Le projet utilise:
- `MinIO` pour les données et artefacts
- `PostgreSQL` pour les jobs et métadonnées
- des workers permanents pour les traitements longs
  - préparation de données
  - entraînement du modèle
  - inférence image par image
- `Streamlit` pour l'interface

Le projet lit un dossier local au démarrage:
- `data/raw`

Son contenu est chargé dans MinIO comme jeu de données brut initial.

## Architecture

Services Docker principaux:
- `streamlit-ui`
- `orchestrator-api`
- `ml-preprocessing`
- `model-training`
- `inference-worker`
- `postgres`
- `minio`
- `minio-init`
- `minio-data-seeder`

Volumes Docker nommés:
- `mri_postgres_data`
- `mri_minio_data`

## Démarrage rapide

### 1. Cloner le dépôt

```bash
git clone git@github.com:Dan-Popescu/ESGI-MRI-Brain-Tumor-Classification-Docker.git
cd ESGI-MRI-Brain-Tumor-Classification-Docker
```

### 2. Lancer la stack complète

```bash
docker compose up --build
```

Pour repartir d'un environnement totalement propre:

```bash
docker compose down -v
docker compose up --build
```

### 3. Accéder aux interfaces

- Streamlit: `http://localhost:8501`
- API FastAPI: `http://localhost:8000`
- MinIO API: `http://localhost:9000`
- MinIO Console: `http://localhost:9001`
- PostgreSQL: `localhost:5489`

## Initialisation au démarrage

Au démarrage:
- `minio-init` crée les buckets `datasets` et `models`
- `minio-data-seeder` charge le dataset brut local `data/raw` dans `MinIO`
- `postgres` initialise les tables:
  - `jobs`
  - `artifacts`
  - `inference_results`

## Pipeline de préparation et d'entraînement

### Pipeline métier principal

Le pipeline suit ce flux:

1. `preprocess`
2. `transform`
3. `split`
4. `export_training_dataset`
5. `train_classifier`

### Artefacts produits

Les artefacts principaux sont stockés dans MinIO et référencés dans PostgreSQL:

- `bronze_manifest_current`
- `silver_manifest_current`
- `split_manifest_current`
- `training_dataset_current`
- `model_artifacts_current`

### Où vont les données

Dans MinIO:
- `datasets/raw/...`
- `datasets/bronze-manifests/...`
- `datasets/silver-manifests/...`
- `datasets/splits/...`
- `datasets/training-datasets/...`
- `models/classifier-models/...`

Dans PostgreSQL:
- jobs et statuts
- références d'artefacts
- résultats d'inférence légers

## Interface Streamlit

L'interface comporte deux écrans:

### `Jobs`

Vue technique pour:
- lancer les pipelines
- lancer les jobs unitaires
- suivre les statuts
- consulter l'historique

### `Prediction`

Vue utilisateur pour:
- uploader une image MRI
- lancer une prédiction légère
- afficher automatiquement le résultat
- visualiser le top-k des classes

## Inférence

### Mode léger

Le mode léger fonctionne selon le flux suivant:

1. l'image est uploadée depuis Streamlit ou l'API
2. l'image est stockée dans MinIO
3. un job `predict_image` est créé dans PostgreSQL
4. `inference-worker` traite la demande
5. le modèle courant est chargé depuis MinIO
6. le résultat est stocké dans `inference_results`

Endpoints:
- `POST /inference/predict-image`
- `GET /inference/{request_id}`

## Configurations importantes

Les configurations du runtime sont:
- `conf/spark_preprocess.yaml`
- `conf/spark_transform.yaml`
- `conf/spark_split.yaml`
- `conf/spark_training_dataset.yaml`
- `conf/train.yaml`
- `conf/spark_inference.yaml`

## Développement local

Le projet conserve un environnement conda pour:
- développement local
- vérifications Python
- outils Spark/TensorFlow hors Docker

Il sert surtout au développement et aux vérifications locales.

Voir:
- [docs/SETUP_CONDA.md](docs/SETUP_CONDA.md)

## Commandes utiles

### Redémarrage complet

```bash
docker compose down -v
docker compose up --build
```
