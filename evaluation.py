from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from inference import predict_texts

SEED = 42
TEST_SIZE = 0.2
CLASS_IDS = (0, 1, 2)
CLASS_NAMES = ("Négatif", "Neutre", "Positif")
CSV_CHUNK_SIZE = 5000
PREDICTION_BATCH_SIZE = 512


def evaluate_historical_holdout(
    data_path: str | Path,
    model,
    tokenizer,
    config: dict,
    label_names: list[str],
    progress_callback: Callable[[int, int, int, int], None] | None = None,
) -> dict:
    """Recreate the notebook's stratified 20% holdout and evaluate the saved model."""
    if tuple(label_names) != CLASS_NAMES:
        raise ValueError(
            "L’ordre des classes de l’artefact ne correspond pas au notebook : "
            f"{label_names!r}."
        )

    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Jeu d’évaluation introuvable : {path}")

    started_at = time.perf_counter()
    scores = pd.read_csv(path, usecols=["Score"])["Score"]
    if scores.empty or scores.isna().any():
        raise ValueError("La colonne Score est vide ou contient des valeurs manquantes.")

    scores = pd.to_numeric(scores, errors="raise").to_numpy()
    if not np.isin(scores, (1, 2, 3, 4, 5)).all():
        raise ValueError("La colonne Score doit contenir uniquement les notes de 1 à 5.")

    targets = np.where(scores >= 4, 2, np.where(scores == 3, 1, 0)).astype(np.int64)
    all_indices = np.arange(len(targets))
    _, test_indices = train_test_split(
        all_indices,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=targets,
    )
    test_mask = np.zeros(len(targets), dtype=bool)
    test_mask[test_indices] = True
    expected_test_rows = len(test_indices)

    if progress_callback is not None:
        progress_callback(0, len(targets), 0, expected_test_rows)

    y_true_parts = []
    y_pred_parts = []
    total_rows_read = 0
    test_rows_read = 0

    for chunk in pd.read_csv(
        path,
        usecols=["Score", "Summary", "Text"],
        chunksize=CSV_CHUNK_SIZE,
    ):
        start = total_rows_read
        end = start + len(chunk)
        if end > len(targets):
            raise ValueError("Le fichier a changé pendant l’évaluation.")

        selected_positions = np.flatnonzero(test_mask[start:end])
        if selected_positions.size:
            selected = chunk.iloc[selected_positions]
            summary_texts = selected["Summary"].fillna("").astype(str)
            review_texts = selected["Text"].fillna("").astype(str)
            texts = [
                f"{summary} {text}"
                for summary, text in zip(summary_texts, review_texts)
            ]
            predictions = predict_texts(
                texts,
                model=model,
                tokenizer=tokenizer,
                config=config,
                label_names=label_names,
                batch_size=PREDICTION_BATCH_SIZE,
                allow_empty=True,
            )
            y_true_parts.append(targets[start:end][selected_positions])
            y_pred_parts.extend(label_names.index(prediction) for prediction in predictions)
            test_rows_read += len(selected_positions)

        total_rows_read = end
        if progress_callback is not None:
            progress_callback(
                total_rows_read,
                len(targets),
                test_rows_read,
                expected_test_rows,
            )

    if total_rows_read != len(targets):
        raise ValueError(
            "Le nombre de lignes lues ne correspond pas au nombre de scores "
            f"({total_rows_read} contre {len(targets)})."
        )
    if test_rows_read != expected_test_rows:
        raise ValueError(
            "Le nombre d’avis du holdout traités est inattendu "
            f"({test_rows_read} contre {expected_test_rows})."
        )

    y_true = np.concatenate(y_true_parts)
    y_pred = np.asarray(y_pred_parts, dtype=np.int64)
    precision, recall, f1_score, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        average="macro",
        zero_division=0,
    )
    weighted = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_IDS,
        average="weighted",
        zero_division=0,
    )

    report = pd.DataFrame(
        {
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1_score,
            "Support": support.astype(np.int64),
        },
        index=CLASS_NAMES,
    )
    report.loc["Macro avg"] = [macro[0], macro[1], macro[2], int(support.sum())]
    report.loc["Weighted avg"] = [
        weighted[0],
        weighted[1],
        weighted[2],
        int(support.sum()),
    ]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro[0]),
        "recall_macro": float(macro[1]),
        "f1_macro": float(macro[2]),
        "report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=CLASS_IDS),
        "class_names": list(CLASS_NAMES),
        "sample_count": int(len(y_true)),
        "dataset_rows": int(len(targets)),
        "elapsed_seconds": time.perf_counter() - started_at,
        "split": {
            "test_size": TEST_SIZE,
            "random_state": SEED,
            "stratified": True,
            "target_mapping": {
                "0": "Négatif (Score 1–2)",
                "1": "Neutre (Score 3)",
                "2": "Positif (Score 4–5)",
            },
        },
    }
