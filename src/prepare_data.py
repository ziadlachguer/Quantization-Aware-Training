from pathlib import Path
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split


def prepare_sms_spam_dataset(output_dir: str = "data", seed: int = 42) -> None:
    # 1. Téléchargement depuis Hugging Face Hub (langue : Anglais)
    print("Chargement du dataset 'ucirvine/sms_spam'...")
    raw_dataset = load_dataset("ucirvine/sms_spam", split="train")
    df = raw_dataset.to_pandas()

    initial_count = len(df)
    print(f"Nombre initial de messages bruts : {initial_count}")

    # 2. Nettoyage et déduplication AVANT tout découpage (Anti-Data Leakage)
    df["sms"] = df["sms"].astype(str).str.strip()
    df = df[df["sms"] != ""]
    df = df.drop_duplicates(subset=["sms"]).reset_index(drop=True)

    cleaned_count = len(df)
    duplicates_removed = initial_count - cleaned_count
    print(f"Doublons / lignes vides supprimés : {duplicates_removed}")
    print(f"Messages uniques conservés : {cleaned_count}\n")

    # 3. Double découpage stratifié : 70% Train / 15% Validation / 15% Test
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["label"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=seed,
        stratify=temp_df["label"],
    )

    # 4. Sauvegarde sur disque et audit des proportions
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }

    print("=== Résumé des splits sauvegardés ===")
    for split_name, split_df in splits.items():
        file_path = out_path / f"{split_name}.csv"
        split_df.to_csv(file_path, index=False)

        spam_ratio = split_df["label"].mean() * 100
        spam_count = int(split_df["label"].sum())
        print(
            f"- {split_name.upper():<5} | {len(split_df):>4} SMS "
            f"| Spams : {spam_count:>3} ({spam_ratio:.2f}%) -> {file_path}"
        )


if __name__ == "__main__":
    prepare_sms_spam_dataset()
