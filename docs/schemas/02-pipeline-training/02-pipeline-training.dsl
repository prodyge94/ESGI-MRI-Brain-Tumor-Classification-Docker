workspace "MRI Brain Tumor Classification - Training Pipeline" "Pipeline de préparation des données et d'entraînement." {

    !identifiers hierarchical

    model {
        pipeline = softwareSystem "Training Pipeline" "Flux de préparation et d'entraînement." {
            raw = container "datasets/raw" "Images brutes source dans MinIO." "" "Storage"

            preprocess = container "preprocess" "Construit le manifest bronze." "" "Step"
            bronze = container "manifest_bronze" "Manifest des données pré-traitées." "" "Artifact"

            transform = container "transform" "Produit le manifest silver." "" "Step"
            silver = container "manifest_silver" "Manifest des données transformées." "" "Artifact"

            split = container "split" "Affecte les splits train/val/test." "" "Step"
            splitManifest = container "training manifest" "Manifest avec split_id et splits." "" "Artifact"

            exportDataset = container "export_training_dataset" "Exporte le dataset d'entraînement." "" "Step"
            trainingDataset = container "training-datasets/current" "Dataset parquet + summary." "" "Artifact"

            train = container "train_classifier" "Entraine le modèle." "" "Step"
            model = container "classifier-models/current" "Modèle final publié." "" "Artifact"
        }

        pipeline.raw -> pipeline.preprocess "raw images"
        pipeline.preprocess -> pipeline.bronze "bronze manifest"

        pipeline.bronze -> pipeline.transform "input"
        pipeline.transform -> pipeline.silver "silver manifest"

        pipeline.silver -> pipeline.split "input"
        pipeline.split -> pipeline.splitManifest "split_id + subsets"

        pipeline.splitManifest -> pipeline.exportDataset "input"
        pipeline.exportDataset -> pipeline.trainingDataset "parquet dataset + summary"

        pipeline.trainingDataset -> pipeline.train "input"
        pipeline.train -> pipeline.model "trained model"
    }

    views {
        container pipeline "training-pipeline" {
            include *
            title "Pipeline training"
        }

        styles {
            element "Container" {
                shape RoundedBox
                background #f8fafc
                color #111827
                stroke #3b82f6
            }

            element "Step" {
                background #f8fafc
                color #111827
                stroke #3b82f6
            }

            element "Artifact" {
                shape Cylinder
                background #dcfce7
                color #111827
                stroke #22c55e
            }

            element "Storage" {
                shape Cylinder
                background #dbeafe
                color #111827
                stroke #3b82f6
            }

            relationship "Relationship" {
                color #475569
                thickness 2
                routing Orthogonal
                fontSize 42
            }
        }
    }
}
