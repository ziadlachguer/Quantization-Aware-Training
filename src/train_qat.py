import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.ao.nn.qat as nnqat
import torch.ao.nn.quantized.dynamic as nnqd
from sklearn.metrics import classification_report, f1_score
from torch.ao.quantization import (
    PlaceholderObserver,
    QConfig,
    default_weight_fake_quant,
    prepare_qat,
)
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


def attach_qat_config(model: torch.nn.Module) -> int:
    """
    Attache une configuration QAT (FakeQuantize sur les poids + activations dynamiques)
    uniquement sur les couches nn.Linear du Transformer.
    """
    qat_qconfig = QConfig(
        activation=PlaceholderObserver.with_args(dtype=torch.quint8, is_dynamic=True),
        weight=default_weight_fake_quant,
    )

    linear_count = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.qconfig = qat_qconfig
            linear_count += 1
        else:
            module.qconfig = None
    return linear_count


def convert_qat_to_dynamic_int8(model: torch.nn.Module) -> torch.nn.Module:
    """
    Convertit un modèle QAT (nnqat.Linear) en vrai INT8 dynamique (nnqd.Linear) :
    1. Extrait les poids FP32 adaptés au bruit de quantification via .to_float().
    2. Compresse les couches nn.Linear en INT8 sur CPU via quantize_dynamic.
    """
    def _replace_qat_with_float(module: torch.nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nnqat.Linear):
                float_linear = child.to_float()
                setattr(module, name, float_linear)
            else:
                _replace_qat_with_float(child)

    _replace_qat_with_float(model)
    return torch.ao.quantization.quantize_dynamic(
        model,
        qconfig_spec={torch.nn.Linear},
        dtype=torch.qint8,
    )


def train_qat_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Exécute une époque de fine-tuning avec simulation FakeQuantize sur GPU."""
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
    """Évalue le modèle et suit optionnellement le pic de RAM sur CPU."""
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


def run_qat() -> None:
    set_seed(42)

    qat_epochs = 2
    batch_size = 32
    learning_rate = 1e-5
    max_length = 128

    models_dir = Path("models")
    fp32_checkpoint = models_dir / "minilm_fp32.pt"
    qat_checkpoint = models_dir / "minilm_qat_int8.pt"
    qat_history_path = models_dir / "qat_history.json"
    qat_metrics_path = models_dir / "qat_metrics.json"
    baseline_metrics_path = models_dir / "baseline_metrics.json"

    if not fp32_checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint FP32 introuvable : {fp32_checkpoint}")

    gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_device = torch.device("cpu")
    print(f"Préparation et Fine-Tuning QAT sur : {gpu_device}")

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

    # 1. Chargement des poids entraînés de la Baseline FP32
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    state_dict = torch.load(fp32_checkpoint, map_location=cpu_device, weights_only=True)
    model.load_state_dict(state_dict)

    # 2. Insertion des nœuds FakeQuantize sur les 74 couches nn.Linear
    num_linear = attach_qat_config(model)
    model.train()
    prepare_qat(model, inplace=True)

    qat_nodes = sum(1 for m in model.modules() if isinstance(m, nnqat.Linear))
    print(f"Couches nn.Linear préparées avec FakeQuantize : {qat_nodes} / {num_linear}")

    model.to(gpu_device)
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)

    history = {"train_loss": [], "val_loss": [], "val_f1": []}

    # 3. Fine-tuning QAT (simulation INT8 pendant l'entraînement)
    for epoch in range(1, qat_epochs + 1):
        train_loss = train_qat_epoch(model, train_loader, optimizer, gpu_device)
        val_loss, val_f1, _, _, _ = evaluate(model, val_loader, gpu_device)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_f1"].append(round(val_f1, 4))

        print(
            f"QAT Époque {epoch}/{qat_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val F1 (FakeQuant): {val_f1:.4f}"
        )

    with open(qat_history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # 4. Bascule sur CPU et conversion finale en vrai INT8 (fbgemm)
    print("\nConversion finale du modèle QAT en vrai INT8 sur CPU...")
    del optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    base_ram_mb = get_process_ram_mb()

    torch.backends.quantized.engine = "fbgemm"
    model.to(cpu_device)
    model.eval()
    model = convert_qat_to_dynamic_int8(model)

    quantized_layers = sum(1 for m in model.modules() if isinstance(m, nnqd.Linear))
    print(f"Couches converties en vrai INT8 après QAT : {quantized_layers}")

    torch.save(model.state_dict(), qat_checkpoint)
    disk_size_mb = qat_checkpoint.stat().st_size / (1024 ** 2)
    loaded_ram_mb = get_process_ram_mb()

    # 5. Benchmark d'inférence CPU sur le Test Set scellé
    print("\n=== Démarrage du Benchmark QAT (INT8) sur CPU ===")
    start_time = time.perf_counter()
    test_loss, test_f1, y_true, y_pred, peak_ram_mb = evaluate(
        model, test_loader, cpu_device, track_ram=True
    )
    inference_time_sec = time.perf_counter() - start_time
    ram_delta_mb = peak_ram_mb - base_ram_mb

    print(f"Taille du modèle sur disque : {disk_size_mb:.2f} Mo")
    print(f"RAM avant conversion INT8   : {base_ram_mb:.2f} Mo")
    print(f"RAM après conversion INT8   : {loaded_ram_mb:.2f} Mo")
    print(f"Pic RAM pendant inférence   : {peak_ram_mb:.2f} Mo (Delta : +{ram_delta_mb:.2f} Mo)")
    print(f"Temps inférence (Test set)  : {inference_time_sec:.3f} s")
    print(f"Test Loss                   : {test_loss:.4f}")
    print(f"Test F1-Score (Spam)        : {test_f1:.4f}\n")

    print("Rapport détaillé par classe (Test Set - QAT) :")
    print(classification_report(y_true, y_pred, target_names=["Ham (0)", "Spam (1)"], digits=4))

    if baseline_metrics_path.exists():
        with open(baseline_metrics_path, "r", encoding="utf-8") as f:
            base = json.load(f)
        size_reduction = (1 - disk_size_mb / base["disk_size_mb"]) * 100
        f1_diff = test_f1 - base["test_f1"]
        speedup = base["inference_time_sec"] / inference_time_sec
        print("=== Comparaison immédiate QAT vs Baseline FP32 ===")
        print(f"Réduction taille disque : -{size_reduction:.1f}% ({base['disk_size_mb']} Mo -> {disk_size_mb:.2f} Mo)")
        print(f"Variation Score F1      : {f1_diff:+.4f} ({base['test_f1']} -> {test_f1:.4f})")
        print(f"Accélération inférence  : {speedup:.2f}x ({base['inference_time_sec']}s -> {inference_time_sec:.3f}s)")

    metrics = {
        "variant": "QAT (Quantization-Aware INT8)",
        "model_name": MODEL_NAME,
        "quantized_linear_layers": quantized_layers,
        "test_f1": round(test_f1, 4),
        "test_loss": round(test_loss, 4),
        "disk_size_mb": round(disk_size_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "ram_delta_mb": round(ram_delta_mb, 2),
        "inference_time_sec": round(inference_time_sec, 3),
    }

    with open(qat_metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMétriques QAT sauvegardées dans : {qat_metrics_path}")


if __name__ == "__main__":
    run_qat()
