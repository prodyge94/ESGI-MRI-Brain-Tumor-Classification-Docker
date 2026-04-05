from __future__ import annotations

from pyspark.sql import types as T


def prediction_schema() -> T.StructType:
    return T.StructType(
        [
            T.StructField("request_id", T.StringType(), nullable=True),
            T.StructField("image_id", T.StringType(), nullable=False),
            T.StructField("raw_path", T.StringType(), nullable=False),
            T.StructField("pathology", T.StringType(), nullable=True),
            T.StructField("label_idx", T.IntegerType(), nullable=True),
            T.StructField("transform_version", T.StringType(), nullable=True),
            T.StructField("classifier_pred_idx", T.IntegerType(), nullable=True),
            T.StructField("classifier_pred_label", T.StringType(), nullable=True),
            T.StructField("classifier_confidence", T.DoubleType(), nullable=True),
            T.StructField("classifier_topk_json", T.StringType(), nullable=True),
        ]
    )
