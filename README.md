# Quantification-Aware Training (QAT) & PTQ sur MiniLM pour la Détection de Spam

Projet de Deep Learning — Master 2 Analytique des Données et Intelligence Artificielle (ADIA)  
**Établissement :** Université Ibnou Zohr — Faculté des Sciences d'Agadir (Centre d'Excellence IT)  
**Encadrant :** Pr. Anass Garbaz  
**Équipe :** Ziad Lachguer, Anass Moulim, Abdessamad Rekhami, Fatima Tildi

## Objectif
Analyse du compromis **Précision (Score F1) / Taille / Latence** sur le modèle `microsoft/MiniLM-L12-H384-uncased` appliqué au dataset **UCI SMS Spam Collection** (5 169 SMS uniques en anglais, découpage stratifié 70/15/15) en comparant :
1. **Baseline (Float32)**
2. **Post-Training Dynamic Quantization (PTQ — INT8)**
3. **Quantization-Aware Training (QAT — INT8)**

## Architecture du Projet
```text
projet-qat/
├── Dockerfile                  # Environnement PyTorch 2.4.1 + CUDA 12.1
├── docker-compose.yml          # Orchestration GPU (train) & CPU (benchmark)
├── requirements.txt            # Dépendances verrouillées
├── data/                       # Splits stratifiés (train.csv, val.csv, test.csv)
├── models/reports/             # Tableaux CSV, analyse d'erreurs MD et graphiques 300 DPI
└── src/
    ├── prepare_data.py         # Déduplication & découpage stratifié
    ├── dataset.py              # Dataset PyTorch & tokenization WordPiece
    ├── train_baseline.py       # Fine-tuning FP32 sur GPU & benchmark CPU
    ├── quantize_ptq.py         # Quantification dynamique INT8 (fbgemm)
    ├── train_qat.py            # Simulation FakeQuantize + conversion INT8
    └── evaluate_and_analyze.py # Benchmark CPU isolé, matrices de confusion & erreurs
```

## Exécution Reproductible avec Docker
```bash
# 1. Démarrer l'environnement
docker compose up -d --build

# 2. Préparer les données (déduplication + split stratifié)
docker compose exec qat-lab python -m src.prepare_data

# 3. Entraîner la Baseline FP32
docker compose exec qat-lab python -m src.train_baseline

# 4. Appliquer la Post-Training Quantization (PTQ)
docker compose exec qat-lab python -m src.quantize_ptq

# 5. Exécuter le Quantization-Aware Training (QAT)
docker compose exec qat-lab python -m src.train_qat

# 6. Générer le benchmark isolé, l'analyse d'erreurs et les figures
docker compose exec qat-lab python -m src.evaluate_and_analyze
```

## Résultats Principaux (Benchmark CPU Isolé `fbgemm` — 774 SMS)

| Version du MiniLM | Score F1 | Test Loss | Taille Disque (Mo) | Temps Test Set (s) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline (Float32)** | 0.9843 | 0.0169 | 127.34 | 16.596 |
| **2. PTQ (Post-Training INT8)** | 0.9896 | 0.0145 | 66.22 | 12.272 |
| **3. QAT (Aware Training INT8)** | **0.9896** | **0.0103** | **66.22** | **11.545** |

![Comparaison des performances](models/reports/figures/2_benchmark_comparison.png)
