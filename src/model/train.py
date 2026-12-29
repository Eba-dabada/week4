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

SEEDS = [42, 123, 999]

class LinearModel(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, pad_id: int = 0, use_embedding_bag: bool = True) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.pad_id = pad_id
        self.use_embedding_bag = use_embedding_bag

        if use_embedding_bag:
            self.count_proj = nn.EmbeddingBag(
                num_embeddings=vocab_size,
                embedding_dim=num_classes,
                mode="sum"
            )
            self.bias = nn.Parameter(torch.zeros(num_classes))
        else:
            self.fc = nn.Linear(vocab_size, num_classes)

    def forward(self, input_ids: torch.Tensor, pad_mask: torch.Tensor | None = None,) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        if pad_mask is not None:
            valid = (~pad_mask) & (input_ids != self.pad_id)
        else:
            valid = input_ids != self.pad_id

        if self.use_embedding_bag:
            lengths = valid.sum(dim=1)
            offsets = torch.zeros(batch_size, dtype=torch.long, device=device)
            if batch_size > 1:
                offsets[1:] = torch.cumsum(lengths[:-1], dim=0)

            flat_ids = input_ids[valid]
            pooled = self.count_proj(flat_ids, offsets=offsets)

            has_tokens = (lengths > 0).unsqueeze(1).to(pooled.dtype)
            return pooled * has_tokens + self.bias

        counts = torch.zeros(
            (batch_size, self.vocab_size),
            dtype=torch.float32,
            device=device,
        )
        safe_ids = input_ids.masked_fill(~valid, 0)
        weights = valid.to(torch.float32)
        counts.scatter_add_(1, safe_ids, weights)
        return self.fc(counts) 

def get_metrics(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return{"accuracy": accuracy, "f1": macro_f1}

def evaluate(model, loader, loss_fn, device=None):
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    total_loss = 0.0
    total_samples = 0.0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            labels = batch["labels"].to(device)

            logits= model(input_ids, pad_mask=pad_mask)
            loss = loss_fn(logits, labels)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples if total_samples > 0 else 0.0
    

def get_prediction(model, loader, device=None):
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    all_preds = []
    all_probs =[]
    all_targets = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            labels = batch["labels"].to(device)

            logits= model(input_ids, pad_mask=pad_mask)
            probs = torch.softmax(logits, dim=1).cpu()
            preds = torch.argmax(probs, dim=1)

            all_preds.append(preds)
            all_probs.append(probs)
            all_targets.append(labels.cpu())

    if not all_preds:
        num_classes = model.fc.out_features if hasattr(model, "fc") else 0
        return (
            torch.empty(0, dtype=torch.long),
            torch.empty(0, num_classes, dtype=torch.float32),
            torch.empty(0, dtype=torch.long),
        )

    all_probs = torch.cat(all_probs, dim=0)
    all_preds = torch.cat(all_preds, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    return all_preds, all_probs, all_targets


def save_checkpoint(path, model, optimizer, epoch, best_metric, history, best_epoch=0, metadata=None, include_rng=False):
    checkpoint = {
        "epoch": epoch,
        "best_epoch": best_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_metric": best_metric,
        "history": history,
    }
    if include_rng:
        checkpoint["rng_state"] = torch.get_rng_state()
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state()
    if metadata:
        checkpoint.update(metadata)
    path = pathlib.Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(path)

    

def load_checkpoint(path, model, optimizer=None, map_location=None, restore_rng=False):
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if restore_rng:
        if "rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["rng_state"].cpu())
        if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"].cpu())
    return (
        checkpoint.get("epoch", 0),
        checkpoint.get("best_metric", float("inf")),
        checkpoint.get("best_epoch", 0),
        checkpoint.get("history", {"train_losses": [], "val_losses": []}),
    )
        
def train_model(model, train_loader, val_loader, loss_fn, optimizer, epochs, checkpoint_path="best_model.pt", resume_path="last_checkpoint.pt", resume=False, device=None, metadata=None,
                ):
    if device is None:
        device = next(model.parameters()).device

    start_epoch = 0
    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_epoch = 0
    total_start = time.perf_counter()

    if resume:
        resume_file = pathlib.Path(resume_path)
        if not resume_file.exists():
            raise FileNotFoundError(f"--resume was passed, but checkpoint file does not exist: {resume_file}")
        start_epoch, best_val_loss, best_epoch, history = load_checkpoint(
            resume_path, model, optimizer=optimizer, map_location=device, restore_rng=True
        )
        train_losses = history.get("train_losses", [])
        val_losses = history.get("val_losses", [])
        print(f"Resuming training from epoch {start_epoch + 1}/{epochs}...")

    try:
        for epoch in range(start_epoch, epochs):
            model.train()
            epoch_loss = 0.0
            epoch_start = time.perf_counter()

            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                pad_mask = batch["pad_mask"].to(device)
                labels = batch["labels"].to(device)
                optimizer.zero_grad()
                logits= model(input_ids, pad_mask=pad_mask)
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(train_loader)
            val_loss = evaluate(model, val_loader, loss_fn, device=device)

            train_losses.append(avg_loss)
            val_losses.append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch + 1
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    epoch=best_epoch,
                    best_metric=best_val_loss,
                    history={"train_losses": train_losses, "val_losses": val_losses},
                    best_epoch=best_epoch,
                    metadata=metadata,
                    include_rng=False,
                )

            save_checkpoint(
                resume_path,
                model,
                optimizer,
                epoch=epoch + 1,
                best_metric=best_val_loss,
                history={"train_losses": train_losses, "val_losses": val_losses},
                best_epoch=best_epoch,
                metadata=metadata,
                include_rng=True,
            )
            epoch_time = time.perf_counter() - epoch_start
            print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {avg_loss:.4f} | Val Loss: {val_loss:.4f} |Time: {epoch_time:.1f}s")
    except KeyboardInterrupt:
        print(f"\nTraining interrupted! Safely saved up to epoch {len(train_losses)} in {resume_path}.")
        return train_losses, val_losses, best_epoch, best_val_loss, True

    if pathlib.Path(checkpoint_path).exists():
        load_checkpoint(checkpoint_path, model, map_location=device, restore_rng=False)
        print(f"Best model loaded from epoch {best_epoch} with validation loss {best_val_loss:.4f}")

    return train_losses, val_losses, best_epoch, best_val_loss, False


def plot_losses(train_losses, val_losses, save_path=None):
    epoch_range = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epoch_range, train_losses, label="Train Loss", marker="o", markersize=4)
    plt.plot(epoch_range, val_losses, label="Validation Loss", marker="s", markersize=4)

    plt.title("Training vs. Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)
        print(f"Loss plot saved to {save_path}")

    plt.close()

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
    vocab = Vocab.fit(train_rows, val_rows, test_rows, min_freq=3)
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
    use_embedding_bag = True
    vocab_size = len(vocab.stoi)
    model = LinearModel(
        vocab_size=vocab_size,
        num_classes=num_classes,
        pad_id=pad_id,
        use_embedding_bag=use_embedding_bag,
    ).to(device)   
    

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    resume_path = out_path.with_name("last_" + out_path.name)

    metadata = {
        "model_type": "linear_embedding_bag" if use_embedding_bag else "linear_counts",
        "use_embedding_bag": use_embedding_bag,
        "pad_id": pad_id,
        "seed": args.seed,
        "num_classes": num_classes,
        "class_names": vocab.class_names,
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