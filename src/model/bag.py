import argparse
import pathlib
import sys
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Subset
import time
from src.clean_split import load_jsonl
from src.data import ClincDataset, collate_fn
from src.vocab import Vocab
from functools import partial
from src.model.train import get_metrics, evaluate, get_prediction, save_checkpoint, plot_losses, train_model

class BagOfEmbeddingsModel(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, embed_dim: int = 128, pad_id: int = 0, dropout: float = 0.3) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.num_classes = num_classes
        self.pad_id = pad_id
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim, num_classes)
        

    def forward(self, input_ids: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = (
            ((~pad_mask) & (input_ids != self.pad_id))
            if pad_mask is not None
            else (input_ids != self.pad_id)
        )
        lengths = valid.sum(dim=1, keepdim=True)
        emb = self.embedding(input_ids.masked_fill(~valid, self.pad_id))
        emb = emb * valid.unsqueeze(-1).to(emb.dtype)
        summed = emb.sum(dim=1)
        pooled = summed / lengths.clamp(min=1).to(emb.dtype)
        pooled = pooled * (lengths > 0).to(emb.dtype)
        return self.classifier(self.drop(pooled))
    
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    data_dir = pathlib.Path(args.data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    test_rows = load_jsonl(data_dir / "test.jsonl")
    epochs = args.epochs
    vocab = Vocab.fit(train_rows, val_rows, test_rows)
    pad_id = vocab.stoi[vocab.pad_token]
    num_classes = len(vocab.class_names)

    train_ds = ClincDataset(train_rows, vocab)
    val_ds = ClincDataset(val_rows, vocab)
    collate = partial(collate_fn, pad_id=pad_id)

    batch_size = 64
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    if args.smoke:
        epochs = min(epochs, 2)
        smoke_size = min(256, len(train_ds))
        smoke_subset = Subset(train_ds, range(smoke_size))
        train_loader = DataLoader(smoke_subset, batch_size= train_loader.batch_size, shuffle=True, collate_fn=collate)
    vocab_size = len(vocab.stoi)
    embed_dim = 128
    dropout = 0.3
    model = BagOfEmbeddingsModel(
        vocab_size=vocab_size,
        num_classes=num_classes,
        pad_id=pad_id,
        embed_dim=embed_dim,
        dropout=dropout,
    ).to(device)   
    

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resume_path = out_path.with_name("last_" + out_path.name)

    max_len = getattr(train_ds, "max_len", None)
    unk_token = getattr(vocab, "unk_token", "<unk>")
    unk_id = vocab.stoi.get(unk_token)

    metadata = {
        "model_type": "boe_mean",
        "pooling": "mean",
        "embed_dim": embed_dim,
        "dropout": dropout,
        "pad_id": pad_id,
        "unk_token": unk_token,
        "unk_id": unk_id,
        "max_len": max_len,
        "seed": args.seed,
        "num_classes": num_classes,
        "class_names": list(vocab.class_names),
        "vocab": vocab.to_dict(),
    }

    train_losses, val_losses, best_epoch, best_val_loss, interrupted = train_model(
        model,
        train_loader,
        val_loader,
        loss_fn,
        optimizer,
        epochs=epochs,
        checkpoint_path=out_path,
        resume_path=resume_path,
        resume=args.resume,
        device=device,
        metadata=metadata,
    )

    if interrupted:
        return 130

    save_checkpoint(
        out_path,
        model,
        optimizer,
        epoch=best_epoch,
        best_metric=best_val_loss,
        history={"train_losses": train_losses, "val_losses": val_losses},
        best_epoch=best_epoch,
        metadata=metadata,
        include_rng=False,
    )

    preds, _, y_true = get_prediction(model, val_loader, device=device)
    val_metrics = get_metrics(y_true.numpy(), preds.numpy())
    print(f"Validation Accuracy: {val_metrics['accuracy']:.4f} | Macro F1: {val_metrics['f1']:.4f}")

    if args.plot and not args.smoke:
        plot_losses(train_losses, val_losses, save_path=out_path.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())