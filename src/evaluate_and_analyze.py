import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Backend sans écran obligatoire dans Docker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import seaborn as sns
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.dataset import SpamDataset

MODEL_NAME = "microsoft/MiniLM-L12-H384-uncased"


def get_process_ram_mb() -> float:
    """Retourne l'empreinte mémoire physique (RSS) du processus courant en Mo."""
    return psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)


def load_variant_on_cpu(variant: str) -> tuple[torch.nn.Module, Path]:
    """Charge l'une des 3 variantes sauvegardées (fp32, ptq, qat) sur CPU."""
    torch.backends.quantized.engine = "fbgemm"
    models_dir = Path("models")

    if variant == "fp32":
        ckpt_path = models_dir / "minilm_fp32.pt"
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
    elif variant in ("ptq", "qat"):
        ckpt_path = (
            models_dir / "minilm_ptq_int8.pt"
            if variant == "ptq"
            else models_dir / "minilm_qat_int8.pt"
        )
        # Reconstruit le squelette quantifié dynamique avant de charger les poids INT8
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        model = torch.ao.quantization.quantize_dynamic(
            model,
            qconfig_spec={torch.nn.Linear},
            dtype=torch.qint8,
        )
        state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
    else:
        raise ValueError(f"Variante inconnue : {variant}")

    model.to("cpu")
    model.eval()
    return model, ckpt_path


def run_isolated_benchmark(variant: str) -> None:
    """
    Exécute le benchmark d'une seule variante dans un processus CPU vierge
    (sans contexte CUDA) et affiche le résultat JSON sur stdout.
    """
    gc.collect()
    base_ram_mb = get_process_ram_mb()

    model, ckpt_path = load_variant_on_cpu(variant)
    loaded_ram_mb = get_process_ram_mb()
    disk_size_mb = ckpt_path.stat().st_size / (1024 ** 2)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    test_dataset = SpamDataset("data/test.csv", tokenizer, max_length=128)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_spam_probs: list[float] = []
    peak_ram_mb = loaded_ram_mb

    start_time = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            total_loss += outputs.loss.item()

            probs = torch.softmax(outputs.logits, dim=-1)[:, 1]
            preds = torch.argmax(outputs.logits, dim=-1)

            all_spam_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(batch["labels"].tolist())
            peak_ram_mb = max(peak_ram_mb, get_process_ram_mb())

    inference_time_sec = time.perf_counter() - start_time
    latency_per_sms_ms = (inference_time_sec / len(test_dataset)) * 1000

    labels_map = {
        "fp32": "1. Baseline (Float32)",
        "ptq": "2. PTQ (Post-Training INT8)",
        "qat": "3. QAT (Aware Training INT8)",
    }

    payload = {
        "variant_key": variant,
        "variant_label": labels_map[variant],
        "f1_score": round(f1_score(all_labels, all_preds, pos_label=1), 4),
        "precision": round(precision_score(all_labels, all_preds, pos_label=1), 4),
        "recall": round(recall_score(all_labels, all_preds, pos_label=1), 4),
        "test_loss": round(total_loss / len(test_loader), 4),
        "disk_size_mb": round(disk_size_mb, 2),
        "base_ram_mb": round(base_ram_mb, 2),
        "loaded_ram_mb": round(loaded_ram_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "model_ram_delta_mb": round(peak_ram_mb - base_ram_mb, 2),
        "inference_time_sec": round(inference_time_sec, 3),
        "latency_ms_per_sms": round(latency_per_sms_ms, 2),
        "y_true": all_labels,
        "y_pred": all_preds,
        "spam_probs": [round(p, 4) for p in all_spam_probs],
    }

    print("BENCH_JSON:" + json.dumps(payload))


def generate_figures(results: list[dict], figures_dir: Path) -> None:
    """Génère les 3 planches graphiques haute définition pour le rapport PDF."""
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # --- Figure 1 : Courbes d'apprentissage (Baseline FP32 vs QAT) ---
    base_hist_path = Path("models/baseline_history.json")
    qat_hist_path = Path("models/qat_history.json")

    if base_hist_path.exists() and qat_hist_path.exists():
        with open(base_hist_path, "r", encoding="utf-8") as f:
            base_hist = json.load(f)
        with open(qat_hist_path, "r", encoding="utf-8") as f:
            qat_hist = json.load(f)

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

        # Sous-graphe 1 : Baseline FP32
        epochs_fp32 = range(1, len(base_hist["train_loss"]) + 1)
        axes[0].plot(epochs_fp32, base_hist["train_loss"], "o-", label="Train Loss (FP32)", color="#1f77b4")
        axes[0].plot(epochs_fp32, base_hist["val_loss"], "s--", label="Val Loss (FP32)", color="#ff7f0e")
        axes[0].set_title("Phase 1 : Fine-Tuning Baseline (Float32)")
        axes[0].set_xlabel("Époque")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].set_xticks(list(epochs_fp32))
        axes[0].legend()

        # Sous-graphe 2 : QAT FakeQuantize
        epochs_qat = range(1, len(qat_hist["train_loss"]) + 1)
        axes[1].plot(epochs_qat, qat_hist["train_loss"], "o-", label="Train Loss (FakeQuant)", color="#2ca02c")
        axes[1].plot(epochs_qat, qat_hist["val_loss"], "s--", label="Val Loss (FakeQuant)", color="#d62728")
        axes[1].set_title("Phase 2 : Fine-Tuning QAT (Simulation INT8)")
        axes[1].set_xlabel("Époque QAT")
        axes[1].set_ylabel("Cross-Entropy Loss")
        axes[1].set_xticks(list(epochs_qat))
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(figures_dir / "1_training_curves.png", dpi=300)
        plt.close()

    # --- Figure 2 : Compromis Précision / Taille / RAM / Latence ---
    short_names = ["Baseline\n(FP32)", "PTQ\n(INT8)", "QAT\n(INT8)"]
    colors = ["#3b82f6", "#10b981", "#8b5cf6"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    metrics_to_plot = [
        ("f1_score", "Score F1 (Test Set)", (0.95, 1.00), "{:.4f}"),
        ("disk_size_mb", "Taille Disque (Mo)", (0, 150), "{:.1f} Mo"),
        ("peak_ram_mb", "Pic RAM CPU (Mo)", (0, 1200), "{:.0f} Mo"),
        ("inference_time_sec", "Temps Inférence (s)", (0, 22), "{:.2f} s"),
    ]

    for ax, (key, title, ylim, fmt) in zip(axes, metrics_to_plot):
        vals = [r[key] for r in results]
        bars = ax.bar(short_names, vals, color=colors, width=0.55, edgecolor="black", linewidth=0.7)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(ylim)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + (ylim[1] - ylim[0]) * 0.02,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(figures_dir / "2_benchmark_comparison.png", dpi=300)
    plt.close()

    # --- Figure 3 : Matrices de Confusion côte à côte ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, res, title in zip(axes, results, short_names):
        cm = confusion_matrix(res["y_true"], res["y_pred"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Prédit Ham", "Prédit Spam"],
            yticklabels=["Vrai Ham", "Vrai Spam"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{title.replace(chr(10), ' ')} (F1={res['f1_score']:.4f})", fontweight="bold")

    plt.tight_layout()
    plt.savefig(figures_dir / "3_confusion_matrices.png", dpi=300)
    plt.close()


def run_error_analysis(results: list[dict], report_path: Path) -> None:
    """Analyse les erreurs de classification et les divergences entre FP32, PTQ et QAT."""
    test_df = pd.read_csv("data/test.csv")
    fp32, ptq, qat = results[0], results[1], results[2]

    test_df["pred_fp32"] = fp32["y_pred"]
    test_df["prob_fp32"] = fp32["spam_probs"]
    test_df["pred_ptq"] = ptq["y_pred"]
    test_df["prob_ptq"] = ptq["spam_probs"]
    test_df["pred_qat"] = qat["y_pred"]
    test_df["prob_qat"] = qat["spam_probs"]

    # Cas où au moins un modèle s'est trompé ou a divergé
    errors_or_diffs = test_df[
        (test_df["label"] != test_df["pred_fp32"])
        | (test_df["label"] != test_df["pred_ptq"])
        | (test_df["label"] != test_df["pred_qat"])
    ].copy()

    lines = [
        "# Analyse Qualitative des Erreurs & Impact de la Quantification (Test Set : 774 SMS)\n",
        f"Nombre total de messages ayant généré au moins une erreur sur l'un des 3 modèles : **{len(errors_or_diffs)} / {len(test_df)}**\n",
        "## 1. Détail des messages mal classés ou ayant basculé après quantification\n",
    ]

    print("\n=== ANALYSE DES ERREURS ET DIVERGENCES (TEST SET) ===")
    for idx, row in errors_or_diffs.iterrows():
        true_lbl = "SPAM (1)" if row["label"] == 1 else "HAM (0)"
        status = (
            f"Vrai={true_lbl} | "
            f"FP32={row['pred_fp32']} (p={row['prob_fp32']:.3f}) | "
            f"PTQ={row['pred_ptq']} (p={row['prob_ptq']:.3f}) | "
            f"QAT={row['pred_qat']} (p={row['prob_qat']:.3f})"
        )
        print(f"[Index {idx}] {status}")
        print(f"   SMS : \"{row['sms']}\"\n")

        lines.append(f"### Message #{idx} — {status}")
        lines.append(f"> {row['sms']}\n")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-bench", choices=["fp32", "ptq", "qat"], default=None)
    args = parser.parse_args()

    if args.single_bench:
        run_isolated_benchmark(args.single_bench)
        return

    print("Exécution du benchmark CPU isolé (sans contexte CUDA) pour les 3 modèles...")
    isolated_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    results: list[dict] = []

    for variant in ["fp32", "ptq", "qat"]:
        proc = subprocess.run(
            [sys.executable, "-m", "src.evaluate_and_analyze", "--single-bench", variant],
            env=isolated_env,
            capture_output=True,
            text=True,
            check=True,
        )
        bench_line = [
            line for line in proc.stdout.splitlines() if line.startswith("BENCH_JSON:")
        ][0]
        results.append(json.loads(bench_line.replace("BENCH_JSON:", "")))

    reports_dir = Path("models/reports")
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Tableau comparatif final (Étape 4 du cahier des charges)
    summary_rows = []
    for r in results:
        summary_rows.append(
            {
                "Version du MiniLM": r["variant_label"],
                "Score F1": r["f1_score"],
                "Test Loss": r["test_loss"],
                "Taille Disque (Mo)": r["disk_size_mb"],
                "Pic RAM CPU (Mo)": r["peak_ram_mb"],
                "Empreinte Modèle RAM (Mo)": r["model_ram_delta_mb"],
                "Temps Test Set (s)": r["inference_time_sec"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "final_comparison.csv", index=False)

    print("\n==========================================================================================")
    print("                     TABLEAU COMPARATIF FINAL (BENCHMARK CPU ISOLÉ)                       ")
    print("==========================================================================================")
    print(summary_df.to_string(index=False))
    print("==========================================================================================")

    run_error_analysis(results, reports_dir / "error_analysis.md")
    generate_figures(results, figures_dir)

    print(f"\nTous les livrables d'analyse ont été générés dans : {reports_dir}/")
    print(" - models/reports/final_comparison.csv")
    print(" - models/reports/error_analysis.md")
    print(" - models/reports/figures/1_training_curves.png")
    print(" - models/reports/figures/2_benchmark_comparison.png")
    print(" - models/reports/figures/3_confusion_matrices.png")


if __name__ == "__main__":
    main()
