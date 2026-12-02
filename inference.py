from __future__ import annotations

from collections.abc import Sequence
from typing import Union

import numpy as np
import torch

from model import load_model_artifacts


def load_default_inference():
    return load_model_artifacts("auto")


def preprocess_texts_for_model(texts: Sequence[str], config) -> list[str]:
    if config["backend"] == "transformers":
        return list(texts)
    if config["backend"] == "bilstm":
        from preprocessing import preprocess_text

        return [preprocess_text(text) for text in texts]
    raise ValueError(f"Pipeline de modèle inconnu : {config['backend']!r}.")


def predict_texts(
    texts: Sequence[str],
    model,
    tokenizer,
    config,
    label_names,
    return_proba: bool = False,
    batch_size: int | None = None,
    allow_empty: bool = False,
    already_prepared: bool = False,
):
    """Prédit des textes avec le pipeline correspondant au modèle sélectionné."""
    if not texts:
        raise ValueError("Aucune donnée à analyser.")
    prepared_texts = (
        list(texts) if already_prepared else preprocess_texts_for_model(texts, config)
    )
    if not allow_empty and not any(text.strip() for text in prepared_texts):
        raise ValueError("Aucun commentaire valide à analyser.")
    if batch_size is not None and batch_size < 1:
        raise ValueError("La taille du lot doit être supérieure à zéro.")

    device = next(model.parameters()).device
    model.eval()

    effective_batch_size = batch_size or len(prepared_texts)
    results = []
    probability_batches = []

    with torch.inference_mode():
        for start in range(0, len(prepared_texts), effective_batch_size):
            batch_texts = prepared_texts[start : start + effective_batch_size]
            if config["backend"] == "transformers":
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=config["max_len"],
                    return_tensors="pt",
                )
                encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
                logits = model(**encoded).logits
            elif config["backend"] == "bilstm":
                from preprocessing import texts_to_padded

                sequences = texts_to_padded(tokenizer, batch_texts, config["max_len"])
                inputs = torch.as_tensor(sequences, dtype=torch.long, device=device)
                logits = model(inputs)
            else:
                raise ValueError(f"Pipeline de modèle inconnu : {config['backend']!r}.")
            probabilities = torch.softmax(logits, dim=1).cpu().numpy()
            predictions = logits.argmax(dim=1).cpu().numpy()
            results.extend(label_names[int(index)] for index in predictions)
            probability_batches.append(probabilities)

    if return_proba:
        return results, np.concatenate(probability_batches, axis=0)
    return results


def predict_sentiment(
    texts: Union[str, Sequence[str]],
    model=None,
    tokenizer=None,
    config=None,
    label_names=None,
    return_proba: bool = False,
):
    """Prédit le sentiment pour un commentaire ou une liste de commentaires."""
    if isinstance(texts, str):
        texts = [texts]

    texts = [str(text) for text in texts]
    if not texts:
        raise ValueError("Aucune donnée à analyser.")
    if model is None or tokenizer is None or config is None or label_names is None:
        model, tokenizer, config, label_names, _ = load_default_inference()

    return predict_texts(
        texts,
        model=model,
        tokenizer=tokenizer,
        config=config,
        label_names=label_names,
        return_proba=return_proba,
    )


def predict_proba(texts: Union[str, Sequence[str]], model=None, tokenizer=None, config=None, label_names=None):
    result, probabilities = predict_sentiment(
        texts,
        model=model,
        tokenizer=tokenizer,
        config=config,
        label_names=label_names,
        return_proba=True,
    )
    return result, probabilities
