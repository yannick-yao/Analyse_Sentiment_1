from __future__ import annotations

import re
from typing import Iterable, List

import nltk
import numpy as np
from nltk.corpus import stopwords

nltk.download("stopwords", quiet=True)
NLTK_STOP = set(stopwords.words("english"))


def clean_text_advanced(text: str) -> str:
    """Minuscules + suppression des URLs et des balises HTML."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<[^>]+>|href=\S+", "", text)
    return text


def remove_stopwords(text: str) -> str:
    """Tokenisation simple puis retrait des stopwords NLTK."""
    return " ".join(w for w in re.findall(r"\b\w+\b", str(text).lower()) if w not in NLTK_STOP)


def preprocess_text(text: str) -> str:
    """Chaîne complète de prétraitement utilisée dans le notebook."""
    return remove_stopwords(clean_text_advanced(text))


def texts_to_padded(tokenizer, texts: Iterable[str], max_len: int):
    sequences = tokenizer.texts_to_sequences(texts)
    if max_len < 1:
        raise ValueError("La longueur maximale doit être supérieure à zéro.")

    padded = np.zeros((len(sequences), max_len), dtype=np.int64)
    for row, sequence in enumerate(sequences):
        truncated = sequence[-max_len:]
        padded[row, : len(truncated)] = truncated
    return padded


def prepare_texts(texts: List[str]) -> List[str]:
    return [preprocess_text(text) for text in texts]
