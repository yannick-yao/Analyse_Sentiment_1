from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Literal, Tuple

import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

ModelKind = Literal["multilingual", "lightweight"]
ModelSelection = Literal["auto", "multilingual", "lightweight"]
GIB = 1024**3
MIB = 1024**2


class BiLSTMClassifier(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_classes: int,
        num_layers: int = 1,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
        self.lstm = torch.nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
            num_layers=num_layers,
        )
        self.fc = torch.nn.Linear(hidden_dim * 2, num_classes)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        embedded = self.dropout(self.embedding(inputs))
        _, (hidden, _) = self.lstm(embedded)
        output = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.fc(self.dropout(output))


class LegacyTokenizer:
    def __init__(self, config: dict[str, object]):
        word_index = config["word_index"]
        if isinstance(word_index, str):
            word_index = json.loads(word_index)
        if not isinstance(word_index, dict):
            raise ValueError("Le word_index du tokenizer BiLSTM est invalide.")
        if config["char_level"]:
            raise ValueError("Le tokenizer caractère par caractère n'est pas pris en charge.")

        self.word_index = {str(word): int(index) for word, index in word_index.items()}
        self.num_words = config["num_words"]
        self.lower = config["lower"]
        self.split = config["split"]
        self.filters = config["filters"]
        self.oov_index = self.word_index.get(config["oov_token"])
        self.translation_table = str.maketrans(
            {character: self.split for character in self.filters}
        )

    def texts_to_sequences(self, texts: list[str]) -> list[list[int]]:
        sequences = []
        for text in texts:
            if self.lower:
                text = text.lower()
            tokens = text.translate(self.translation_table).split(self.split)
            sequence = []
            for token in tokens:
                if not token:
                    continue
                index = self.word_index.get(token)
                if index is None or (
                    self.num_words is not None and index >= self.num_words
                ):
                    if self.oov_index is not None:
                        sequence.append(self.oov_index)
                else:
                    sequence.append(index)
            sequences.append(sequence)
        return sequences


def detect_model_resources() -> dict[str, int | bool | str]:
    root = Path(__file__).resolve().parent
    multilingual_dir = root / "models" / "sentiment_multilingual"
    multilingual_weights = multilingual_dir / "model.safetensors"
    required_multilingual_files = (
        multilingual_weights,
        multilingual_dir / "config.json",
        multilingual_dir / "tokenizer.json",
        multilingual_dir / "tokenizer_config.json",
        multilingual_dir / "best_model_info.json",
    )
    lightweight_files = (
        root / "models" / "best_model.pt",
        root / "models" / "tokenizer.json",
        root / "models" / "best_model_info.json",
    )

    virtual_memory = psutil.virtual_memory()
    available_ram = virtual_memory.available
    total_ram = virtual_memory.total
    physical_cores = psutil.cpu_count(logical=False) or 1
    logical_cores = psutil.cpu_count(logical=True) or physical_cores
    cpu_model = platform.processor() or "Non détecté"
    multilingual_available = all(path.is_file() for path in required_multilingual_files)
    lightweight_available = all(path.is_file() for path in lightweight_files)
    weights_size = multilingual_weights.stat().st_size if multilingual_weights.is_file() else 0
    lightweight_size = lightweight_files[0].stat().st_size if lightweight_files[0].is_file() else 0
    required_ram = weights_size * 2 + GIB
    required_lightweight_ram = lightweight_size * 2 + 512 * MIB
    lightweight_eligible = (
        lightweight_available and available_ram >= required_lightweight_ram
    )

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        free_vram, total_vram = torch.cuda.mem_get_info()
        gpu_name = torch.cuda.get_device_name(torch.cuda.current_device())
    else:
        free_vram = 0
        total_vram = 0
        gpu_name = "Aucun GPU CUDA détecté"
    required_vram = weights_size * 3 // 2 + 512 * MIB
    cuda_suitable = cuda_available and free_vram >= required_vram
    enough_ram = available_ram >= required_ram
    multilingual_eligible = multilingual_available and enough_ram

    if not multilingual_available:
        recommendation = "lightweight"
        reason = "Les artefacts du modèle multilingue ne sont pas tous présents."
    elif not enough_ram:
        recommendation = "lightweight"
        reason = "La mémoire vive disponible est insuffisante pour charger XLM-RoBERTa."
    elif (
        not cuda_suitable
        and physical_cores < 4
        and lightweight_eligible
    ):
        recommendation = "lightweight"
        reason = "La machine a peu de cœurs CPU et aucun GPU avec assez de mémoire."
    else:
        recommendation = "multilingual"
        reason = (
            "XLM-RoBERTa peut être utilisé sur le GPU."
            if cuda_suitable
            else "La mémoire vive et le nombre de cœurs CPU permettent l'inférence multilingue."
        )

    return {
        "available_ram": available_ram,
        "total_ram": total_ram,
        "required_ram": required_ram,
        "required_lightweight_ram": required_lightweight_ram,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "cpu_model": cpu_model,
        "free_vram": free_vram,
        "total_vram": total_vram,
        "gpu_name": gpu_name,
        "required_vram": required_vram,
        "cuda_suitable": cuda_suitable,
        "multilingual_available": multilingual_available,
        "multilingual_eligible": multilingual_eligible,
        "lightweight_available": lightweight_available,
        "lightweight_eligible": lightweight_eligible,
        "recommended_model": recommendation,
        "recommendation_reason": reason,
    }


def choose_model_kind(
    profile: dict[str, int | bool | str],
    selection: ModelSelection,
    *,
    allow_insufficient_ram: bool = False,
) -> ModelKind:
    model_kind = (
        profile["recommended_model"] if selection == "auto" else selection
    )
    if model_kind == "multilingual":
        if not profile["multilingual_available"]:
            raise FileNotFoundError("Les fichiers du modèle multilingue sont incomplets.")
        if not profile["multilingual_eligible"] and not allow_insufficient_ram:
            required_ram = int(profile["required_ram"]) / GIB
            available_ram = int(profile["available_ram"]) / GIB
            raise MemoryError(
                "Mémoire insuffisante pour charger XLM-RoBERTa : "
                f"{available_ram:.1f} Gio disponibles, environ {required_ram:.1f} Gio requis."
            )
        return "multilingual"
    if model_kind == "lightweight":
        if not profile["lightweight_available"]:
            raise FileNotFoundError("Les fichiers du modèle BiLSTM sont incomplets.")
        if not profile["lightweight_eligible"]:
            raise MemoryError("Mémoire vive insuffisante pour charger le modèle BiLSTM.")
        return "lightweight"
    raise ValueError(f"Modèle inconnu : {model_kind!r}.")


def _load_multilingual_model(
    root: Path,
    profile: dict[str, int | bool | str],
) -> Tuple[torch.nn.Module, PreTrainedTokenizerBase, dict[str, object], list[str], torch.device]:
    model_dir = root / "models" / "sentiment_multilingual"
    info_path = model_dir / "best_model_info.json"
    with info_path.open("r", encoding="utf-8") as file:
        info = json.load(file)

    max_len = info["max_len"]
    if not isinstance(max_len, int) or max_len < 1:
        raise ValueError(f"Longueur maximale de tokenisation invalide : {max_len!r}.")

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        local_files_only=True,
    )
    label_names = [model.config.id2label[index] for index in range(model.config.num_labels)]
    device = torch.device("cuda" if profile["cuda_suitable"] else "cpu")
    model.to(device)
    model.eval()
    config = {
        "max_len": max_len,
        "backend": "transformers",
        "model_kind": "multilingual",
        "display_name": "XLM-RoBERTa multilingue",
    }
    return model, tokenizer, config, label_names, device


def _load_lightweight_model(
    root: Path,
) -> Tuple[torch.nn.Module, LegacyTokenizer, dict[str, object], list[str], torch.device]:
    models_dir = root / "models"
    model_path = models_dir / "best_model.pt"
    tokenizer_path = models_dir / "tokenizer.json"
    info_path = models_dir / "best_model_info.json"

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["config"]
    with info_path.open("r", encoding="utf-8") as file:
        label_names = json.load(file)["label_names"]
    label_names = [label.replace("\ufffd", "é") for label in label_names]

    with tokenizer_path.open("r", encoding="utf-8") as file:
        serialized_tokenizer = json.load(file)
    tokenizer = LegacyTokenizer(serialized_tokenizer["config"])

    model = BiLSTMClassifier(
        vocab_size=model_config["max_words"],
        embed_dim=model_config["embed_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_classes=len(label_names),
        num_layers=model_config["num_layers"],
        dropout=model_config["dropout"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device("cpu")
    model.to(device)
    model.eval()
    config = {
        "max_len": model_config["max_len"],
        "backend": "bilstm",
        "model_kind": "lightweight",
        "display_name": "BiLSTM léger (principalement anglais)",
    }
    return model, tokenizer, config, label_names, device


def load_model_artifacts(
    model_kind: ModelSelection = "auto",
    *,
    allow_insufficient_ram: bool = False,
) -> Tuple[torch.nn.Module, object, dict[str, object], list[str], torch.device]:
    root = Path(__file__).resolve().parent
    profile = detect_model_resources()
    model_kind = choose_model_kind(
        profile,
        model_kind,
        allow_insufficient_ram=allow_insufficient_ram,
    )

    if model_kind == "multilingual":
        return _load_multilingual_model(root, profile)

    if model_kind == "lightweight":
        return _load_lightweight_model(root)

    raise ValueError(f"Modèle inconnu : {model_kind!r}.")
