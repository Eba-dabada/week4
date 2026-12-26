import torch
from torch.utils.data import Dataset
from src.vocab import Vocab

class ClincDataset(Dataset):
    def __init__(self, rows: list[dict], vocab: Vocab):
        self.rows = rows
        self.vocab = vocab
        self.label_to_id = {name: i for i, name in enumerate(vocab.class_names)}
        
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]
        ids = self.vocab.encode(row["text"])[: self.vocab.max_len]
        intent_id = self.label_to_id[row["intent"]]
        data = {"input_ids": ids, "label": intent_id}
        return data

def collate_fn(batch, pad_id: int = 0):
    T = max(len(item["input_ids"]) for item in batch)
    B = len(batch)
    lengths = torch.tensor([len(item["input_ids"]) for item in batch], dtype=torch.long)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    for i, item in enumerate(batch):
        ids = item["input_ids"]
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    pad_mask = torch.arange(T).unsqueeze(0) >= lengths.unsqueeze(1)
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    return {"input_ids": input_ids, "lengths": lengths, "pad_mask": pad_mask, "labels": labels}