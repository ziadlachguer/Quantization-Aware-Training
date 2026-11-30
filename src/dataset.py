import pandas as pd
import torch
from torch.utils.data import Dataset


class SpamDataset(Dataset):
    """
    Dataset PyTorch personnalisé pour la classification de SMS (Ham vs Spam).
    Transforme chaque message brut en tenseurs d'entrée compatibles avec MiniLM.
    """

    def __init__(self, csv_path: str, tokenizer, max_length: int = 128) -> None:
        df = pd.read_csv(csv_path)
        self.texts = df["sms"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }
