# Setup Conda

Cette documentation concerne uniquement le **développement local**.

Le projet utilise:
- `docker compose`
- `MinIO`
- `PostgreSQL`
- workers Docker

L'environnement conda sert à:
- lire et modifier le code localement
- lancer des vérifications Python
- travailler avec Spark et TensorFlow hors conteneurs si nécessaire

## 1. Créer l'environnement

```bash
scripts/bootstrap_conda.sh
```

Nom par défaut:
- `mri-brain-tumor`

Pour mettre à jour un environnement existant:

```bash
scripts/bootstrap_conda.sh --update
```

Pour utiliser un nom dédié:

```bash
scripts/bootstrap_conda.sh --name mri-brain-tumor-alice
```

Avec les extras GPU TensorFlow sous Linux:

```bash
scripts/bootstrap_conda.sh --with-gpu
```

## 2. Activer l'environnement

```bash
conda activate mri-brain-tumor
```

Les hooks conda du projet configurent automatiquement:
- `JAVA_HOME=$CONDA_PREFIX`
- `PYSPARK_PYTHON=$CONDA_PREFIX/bin/python`
- `PYSPARK_DRIVER_PYTHON=$CONDA_PREFIX/bin/python`
- `PYTHONPATH=<project_root>/src:$PYTHONPATH`

## 3. Vérifier le setup local

```bash
python scripts/doctor.py
```

## 4. Usage de conda dans ce projet

L'environnement conda sert pour:
- le développement local
- les vérifications Python
- les outils Spark et TensorFlow installés sur la machine

L'exécution de l'application utilise:
- le pipeline lit et écrit dans `MinIO`
- l'orchestration passe par `PostgreSQL`
- l'inférence légère passe par l'API et le worker Docker

## 5. Si vous voulez seulement exécuter le projet

Préférez:

```bash
docker compose up --build
```
