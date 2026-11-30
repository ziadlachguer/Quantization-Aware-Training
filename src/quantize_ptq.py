import gc
import json
import os
import time
from pathlib import Path

import psutil
import torch
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.dataset import SpamDataset

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"


def get_process_ram_mb() -> float:
    """Retourne la mémoire physique (RSS) utilisée par le processus en Mo."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 ** 2)


def evaluate_cpu(
    model: torch.nn.Module,
    dataloader: DataLoader,
) -> tuple[float, float, list[int], list[int], float]:
    """Évalue le modèle quantifié sur CPU et suit le pic de RAM."""
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    peak_ram_mb = get_process_ram_mb()

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            total_loss += outputs.loss.item()

            preds = torch.argmax(outputs.logits, dim=-1)
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

            peak_ram_mb = max(peak_ram_mb, get_process_ram_mb())

    avg_loss = total_loss / len(dataloader)
    f1 = f1_score(all_labels, all_preds, pos_label=1)
    return avg_loss, f1, all_labels, all_preds, peak_ram_mb


def run_ptq() -> None:
    # 1. Configuration du moteur matériel CPU pour les opérations INT8 (x86_64)
    torch.backends.quantized.engine = "fbgemm"
    cpu_device = torch.device("cpu")

    models_dir = Path("models")
    fp32_checkpoint = models_dir / "minilm_fp32.pt"
    ptq_checkpoint = models_dir / "minilm_ptq_int8.pt"
    baseline_metrics_path = models_dir / "baseline_metrics.json"
    ptq_metrics_path = models_dir / "ptq_metrics.json"

    if not fp32_checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint FP32 introuvable : {fp32_checkpoint}")

    gc.collect()
    base_ram_mb = get_process_ram_mb()

    # 2. Chargement de la Baseline FP32 sur CPU
    print("Chargement du modèle Baseline FP32 sur CPU...")
    model_fp32 = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    state_dict = torch.load(fp32_checkpoint, map_location=cpu_device, weights_only=True)
    model_fp32.load_state_dict(state_dict)
    model_fp32.to(cpu_device)
    model_fp32.eval()

    # 3. Application de la Post-Training Dynamic Quantization (FP32 -> INT8)
    print("Application de la Post-Training Quantization (INT8 sur nn.Linear)...")
    model_ptq = torch.ao.quantization.quantize_dynamic(
        model_fp32,
        qconfig_spec={torch.nn.Linear},
        dtype=torch.qint8,
    )

    # Libération immédiate du modèle FP32 pour mesurer uniquement la RAM du modèle INT8
    del model_fp32, state_dict
    gc.collect()

    # Comptage des couches quantifiées pour l'audit technique
    quantized_layers = sum(
        1 for m in model_ptq.modules() if "DynamicQuantizedLinear" in type(m).__name__
    )
    print(f"Nombre de couches nn.Linear converties en INT8 : {quantized_layers}")

    # 4. Sauvegarde sur disque et mesure de la taille
    torch.save(model_ptq.state_dict(), ptq_checkpoint)
    disk_size_mb = ptq_checkpoint.stat().st_size / (1024 ** 2)
    loaded_ram_mb = get_process_ram_mb()

    # 5. Benchmark d'inférence sur le Test Set scellé (protocole strictement identique)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    test_dataset = SpamDataset("data/test.csv", tokenizer, max_length=128)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    print("\n=== Démarrage du Benchmark PTQ (INT8) sur CPU ===")
    start_time = time.perf_counter()
    test_loss, test_f1, y_true, y_pred, peak_ram_mb = evaluate_cpu(model_ptq, test_loader)
    inference_time_sec = time.perf_counter() - start_time

    ram_delta_mb = peak_ram_mb - base_ram_mb

    print(f"Taille du modèle sur disque : {disk_size_mb:.2f} Mo")
    print(f"RAM avant chargement modèle : {base_ram_mb:.2f} Mo")
    print(f"RAM après chargement modèle : {loaded_ram_mb:.2f} Mo")
    print(f"Pic RAM pendant inférence   : {peak_ram_mb:.2f} Mo (Delta : +{ram_delta_mb:.2f} Mo)")
    print(f"Temps inférence (Test set)  : {inference_time_sec:.3f} s")
    print(f"Test Loss                   : {test_loss:.4f}")
    print(f"Test F1-Score (Spam)        : {test_f1:.4f}\n")

    print("Rapport détaillé par classe (Test Set - PTQ) :")
    print(classification_report(y_true, y_pred, target_names=["Ham (0)", "Spam (1)"], digits=4))

    # Comparaison directe avec la Baseline si disponible
    if baseline_metrics_path.exists():
        with open(baseline_metrics_path, "r", encoding="utf-8") as f:
            base = json.load(f)
        size_reduction = (1 - disk_size_mb / base["disk_size_mb"]) * 100
        f1_diff = test_f1 - base["test_f1"]
        speedup = base["inference_time_sec"] / inference_time_sec
        print("=== Comparaison immédiate vs Baseline FP32 ===")
        print(f"Réduction taille disque : -{size_reduction:.1f}% ({base['disk_size_mb']} Mo -> {disk_size_mb:.2f} Mo)")
        print(f"Variation Score F1      : {f1_diff:+.4f} ({base['test_f1']} -> {test_f1:.4f})")
        print(f"Accélération inférence  : {speedup:.2f}x ({base['inference_time_sec']}s -> {inference_time_sec:.3f}s)")

    metrics = {
        "variant": "PTQ (Dynamic INT8)",
        "model_name": MODEL_NAME,
        "quantized_linear_layers": quantized_layers,
        "test_f1": round(test_f1, 4),
        "test_loss": round(test_loss, 4),
        "disk_size_mb": round(disk_size_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "ram_delta_mb": round(ram_delta_mb, 2),
        "inference_time_sec": round(inference_time_sec, 3),
    }

    with open(ptq_metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMétriques PTQ sauvegardées dans : {ptq_metrics_path}")


if __name__ == "__main__":
    run_ptq()
