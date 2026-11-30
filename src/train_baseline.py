import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sklearn.metrics import classification_report, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.dataset import SpamDataset

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"


def set_seed(seed: int = 42) -> None:
    """Fixe toutes les graines aléatoires pour garantir la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_process_ram_mb() -> float:
    """Retourne la mémoire physique (RSS) utilisée par le processus en Mo."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Entraîne le modèle sur une époque complète en FP32 et retourne la perte moyenne."""
    model.train()
    total_loss = 0.0

    for batch in dataloader:
        optimizer.zero_grad()

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss
        loss.backward()

        # Clipping de gradient pour stabiliser le fine-tuning du Transformer
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    track_ram: bool = False,
) -> tuple[float, float, list[int], list[int], float]:
    """
    Évalue le modèle sur un DataLoader.
    Si track_ram=True, mesure le pic de RAM atteint pendant les passes forward.
    """
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    peak_ram_mb = get_process_ram_mb()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            total_loss += outputs.loss.item()

            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            if track_ram:
                peak_ram_mb = max(peak_ram_mb, get_process_ram_mb())

    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(all_labels, all_preds, pos_label=1)
    return avg_loss, f1, all_labels, all_preds, peak_ram_mb


def run_cpu_benchmark(
    checkpoint_path: Path,
    test_loader: DataLoader,
    metrics_output_path: Path,
) -> None:
    """
    Recharge le meilleur modèle sur CPU et mesure :
    1. La taille du fichier sur disque (Mo)
    2. La consommation RAM avant et pendant l'inférence (Mo)
    3. Le score F1 sur le jeu de test scellé
    """
    print("\n=== Démarrage du Benchmark Baseline (FP32) sur CPU ===")

    # Nettoyage mémoire avant prise de mesure
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    cpu_device = torch.device("cpu")
    base_ram_mb = get_process_ram_mb()

    # Chargement du modèle FP32 directement sur CPU
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    state_dict = torch.load(checkpoint_path, map_location=cpu_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(cpu_device)
    model.eval()

    loaded_ram_mb = get_process_ram_mb()
    disk_size_mb = checkpoint_path.stat().st_size / (1024 ** 2)

    start_time = time.perf_counter()
    test_loss, test_f1, y_true, y_pred, peak_ram_mb = evaluate(
        model, test_loader, cpu_device, track_ram=True
    )
    inference_time_sec = time.perf_counter() - start_time

    ram_delta_mb = peak_ram_mb - base_ram_mb

    print(f"Taille du modèle sur disque : {disk_size_mb:.2f} Mo")
    print(f"RAM avant chargement modèle : {base_ram_mb:.2f} Mo")
    print(f"RAM après chargement modèle : {loaded_ram_mb:.2f} Mo")
    print(f"Pic RAM pendant inférence   : {peak_ram_mb:.2f} Mo (Delta : +{ram_delta_mb:.2f} Mo)")
    print(f"Temps inférence (Test set)  : {inference_time_sec:.3f} s")
    print(f"Test Loss                   : {test_loss:.4f}")
    print(f"Test F1-Score (Spam)        : {test_f1:.4f}\n")

    print("Rapport détaillé par classe (Test Set) :")
    print(classification_report(y_true, y_pred, target_names=["Ham (0)", "Spam (1)"], digits=4))

    metrics = {
        "variant": "Baseline (Float32)",
        "model_name": MODEL_NAME,
        "test_f1": round(test_f1, 4),
        "test_loss": round(test_loss, 4),
        "disk_size_mb": round(disk_size_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "ram_delta_mb": round(ram_delta_mb, 2),
        "inference_time_sec": round(inference_time_sec, 3),
    }

    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Métriques sauvegardées dans : {metrics_output_path}")


def main() -> None:
    set_seed(42)

    epochs = 4
    batch_size = 32
    learning_rate = 3e-5
    max_length = 128

    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / "minilm_fp32.pt"
    history_path = models_dir / "baseline_history.json"
    metrics_path = models_dir / "baseline_metrics.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entraînement Baseline FP32 sur : {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = SpamDataset("data/train.csv", tokenizer, max_length=max_length)
    val_dataset = SpamDataset("data/val.csv", tokenizer, max_length=max_length)
    test_dataset = SpamDataset("data/test.csv", tokenizer, max_length=max_length)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    best_val_f1 = 0.0
    history = {"train_loss": [], "val_loss": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_f1, _, _, _ = evaluate(model, val_loader, device)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_f1"].append(round(val_f1, 4))

        print(
            f"Époque {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Nouveau meilleur checkpoint sauvegardé ({best_model_path})")

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Libère le modèle GPU avant le benchmark CPU
    del model, optimizer
    run_cpu_benchmark(best_model_path, test_loader, metrics_path)


if __name__ == "__main__":
    main()
