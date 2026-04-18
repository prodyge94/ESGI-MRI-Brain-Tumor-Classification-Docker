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
  - inférence batch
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
- `inference-batch-worker`
- `postgres`
- `minio`
- `minio-init`
- `minio-data-seeder`

Volumes Docker nommés:
- `mri_postgres_data`
- `mri_minio_data`

## Schémas

### 1. Architecture globale

- [01-architecture-globale-slide.mmd](docs/schemas/01-architecture-globale/01-architecture-globale-slide.mmd)

![Architecture globale](docs/schemas/01-architecture-globale/01-architecture-globale-readme.png)

### 2. Pipeline de préparation et d'entraînement

- [02-pipeline-training.dsl](docs/schemas/02-pipeline-training/02-pipeline-training.dsl)

![Pipeline training](docs/schemas/02-pipeline-training/02-pipeline-training-readme.png)

### 3. Inférence image unique

- [03-inference-image-unique.mmd](docs/schemas/03-inference-image-unique/03-inference-image-unique.mmd)

![Inférence image unique](docs/schemas/03-inference-image-unique/03-inference-image-unique-readme.png)

### 4. Inférence batch

- [04-inference-batch.mmd](docs/schemas/04-inference-batch/04-inference-batch.mmd)

![Inférence batch](docs/schemas/04-inference-batch/04-inference-batch-readme.png)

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
  - `inference_batch_results`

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
- résultats d'inférence batch

## Interface Streamlit

L'interface comporte deux écrans:

### `Jobs`

Vue technique pour:
- lancer les pipelines
- lancer les jobs unitaires
- lancer l'inférence batch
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

### Mode batch

Le mode batch fonctionne selon deux entrées possibles:
- `manifest`
- `raw_prefix`

Le flux batch suit ce principe:

1. une requête `predict_batch` est soumise via l'API ou l'écran `Jobs`
2. un job est créé dans PostgreSQL
3. `inference-batch-worker` traite la demande
4. les prédictions sont écrites dans MinIO sous `datasets/inference-batches/...`
5. un résumé est enregistré dans `inference_batch_results`

Sorties batch:
- `predictions.parquet`
- `summary.json`

Endpoints:
- `POST /inference/predict-batch`
- `GET /inference/batch/{request_id}`

## Configurations importantes

Les configurations du runtime sont:
- `conf/spark_preprocess.yaml`
- `conf/spark_transform.yaml`
- `conf/spark_split.yaml`
- `conf/spark_training_dataset.yaml`
- `conf/train.yaml`
- `conf/spark_inference.yaml`
