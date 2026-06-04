import argparse
import os
import random
from dataclasses import dataclass
from typing import Optional

import h5py
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


@dataclass
class Trajectory:
    actions: np.ndarray


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_trajectories(path: str) -> list[Trajectory]:
    trajectories = []

    with h5py.File(path, "r") as f:
        for demo in sorted(f["data"].keys()):
            actions = np.asarray(f["data"][demo]["actions"], dtype=np.float32)

            if actions.ndim == 1:
                actions = actions[:, None]

            actions = actions[np.isfinite(actions).all(axis=1)]

            if len(actions) > 1:
                trajectories.append(Trajectory(actions))

    return trajectories


def make_window_features(actions: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    n = len(actions)
    window_size = max(2, min(window_size, n))
    stride = max(1, stride)

    starts = list(range(0, max(1, n - window_size + 1), stride))
    last_start = max(0, n - window_size)

    if starts[-1] != last_start:
        starts.append(last_start)

    features = []

    for start in starts:
        x = actions[start:start + window_size]
        features.append(np.r_[x.mean(0), x.std(0), x[-1] - x[0]])

    return np.asarray(features, dtype=np.float32)


def make_features(traj: Trajectory, mode: str, window_size: int, stride: int) -> np.ndarray:
    if mode == "action":
        return traj.actions
    if mode == "window":
        return make_window_features(traj.actions, window_size, stride)

    raise ValueError(f"Unknown activity mode: {mode}")


def fit_activity_encoder(
    trajectories: list[Trajectory],
    mode: str,
    n_clusters: int,
    window_size: int,
    stride: int,
    seed: int,
):
    features = [
        make_features(traj, mode, window_size, stride)
        for traj in trajectories
    ]
    features = np.concatenate(features, axis=0)

    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto")
    kmeans.fit(features)

    return scaler, kmeans


def remove_repeated(labels: list[int]) -> list[int]:
    result = []

    for label in labels:
        label = int(label)

        if not result or result[-1] != label:
            result.append(label)

    return result


def shorten_sequence(tokens: list[str], max_events: Optional[int]) -> list[str]:
    if max_events is None or len(tokens) <= max_events:
        return tokens

    result = []

    for idx in np.array_split(np.arange(len(tokens)), max_events):
        majority = pd.Series([tokens[i] for i in idx]).mode().iloc[0]

        if not result or result[-1] != majority:
            result.append(majority)

    return result


def build_activity_sequences(
    trajectories: list[Trajectory],
    scaler,
    kmeans,
    mode: str,
    window_size: int,
    stride: int,
    max_events: Optional[int],
) -> list[list[str]]:
    sequences = []

    for traj in trajectories:
        features = make_features(traj, mode, window_size, stride)
        labels = kmeans.predict(scaler.transform(features))
        labels = remove_repeated(labels.tolist())

        tokens = [f"A{x}" for x in labels]
        tokens = shorten_sequence(tokens, max_events)

        if len(tokens) > 1:
            sequences.append(tokens)

    return sequences


def build_event_log(sequences: list[list[str]]) -> pd.DataFrame:
    rows = []

    for case_id, seq in enumerate(sequences):
        for event_id, activity in enumerate(seq):
            rows.append({
                "case_id": case_id,
                "event_id": event_id,
                "activity": activity,
            })

    return pd.DataFrame(rows)


def make_prefix_data(event_log: pd.DataFrame, vocab: Optional[dict[str, int]] = None):
    if vocab is None:
        activities = sorted(event_log["activity"].unique())
        vocab = {activity: i for i, activity in enumerate(activities)}

    x, y, meta = [], [], []

    for case_id, group in event_log.groupby("case_id"):
        seq = group.sort_values("event_id")["activity"].tolist()
        seq = [activity for activity in seq if activity in vocab]
        ids = [vocab[activity] for activity in seq]

        for i in range(1, len(ids)):
            x.append(ids[:i])
            y.append(ids[i])
            meta.append({
                "case_id": int(case_id),
                "prefix_len": i,
                "prefix": " ".join(seq[:i]),
                "actual_next_activity": seq[i],
            })

    return x, y, pd.DataFrame(meta), vocab


class PrefixDataset(Dataset):
    def __init__(self, x, y, indices=None):
        self.x = x
        self.y = y
        self.indices = list(range(len(y))) if indices is None else list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        seq = torch.tensor(self.x[idx], dtype=torch.long)

        return seq, len(seq), torch.tensor(self.y[idx], dtype=torch.long), idx


def collate_fn(batch):
    sequences, lengths, labels, indices = zip(*batch)

    max_len = max(len(seq) for seq in sequences)
    padded = torch.zeros(len(sequences), max_len, dtype=torch.long)

    for i, seq in enumerate(sequences):
        padded[i, :len(seq)] = seq

    return (
        padded,
        torch.tensor(lengths, dtype=torch.long),
        torch.stack(labels),
        torch.tensor(indices, dtype=torch.long),
    )


class GRUClassifier(nn.Module):
    def __init__(self, n_classes: int, emb_dim: int, hidden_dim: int, n_layers: int, dropout: float):
        super().__init__()

        self.embedding = nn.Embedding(n_classes, emb_dim)
        self.gru = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, lengths):
        x = self.embedding(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)

        return self.head(self.dropout(h[-1]))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    y_true, y_pred = [], []

    for x, lengths, y, _ in loader:
        x = x.to(device)
        lengths = lengths.to(device)

        pred = model(x, lengths).argmax(1).cpu().numpy().tolist()

        y_pred.extend(pred)
        y_true.extend(y.numpy().tolist())

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_model(x, y, n_classes: int, args, device):
    labels = np.asarray(y)
    indices = np.arange(len(labels))

    counts = np.bincount(labels, minlength=n_classes)
    stratify = labels if counts[counts > 0].min() >= 2 else None

    train_idx, val_idx = train_test_split(
        indices,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=stratify,
    )

    train_loader = DataLoader(
        PrefixDataset(x, y, train_idx),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        PrefixDataset(x, y, val_idx),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = GRUClassifier(
        n_classes,
        args.embedding_dim,
        args.hidden_dim,
        args.layers,
        args.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    loss_fn = nn.CrossEntropyLoss()

    best_state = None
    best_f1 = -1.0
    best_epoch = 0
    wait = 0

    print(f"device: {device}")
    print(f"train samples: {len(train_idx)}, val samples: {len(val_idx)}")

    for epoch in range(1, args.epochs + 1):
        model.train()

        for x_batch, lengths, y_batch, _ in train_loader:
            x_batch = x_batch.to(device)
            lengths = lengths.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_batch, lengths), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        val_score = evaluate(model, val_loader, device)

        if val_score["macro_f1"] > best_f1:
            best_f1 = val_score["macro_f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        if epoch == 1 or epoch % args.print_every == 0:
            train_score = evaluate(model, train_loader, device)
            print(
                f"epoch {epoch:03d} | "
                f"train acc {train_score['accuracy']:.3f}, f1 {train_score['macro_f1']:.3f} | "
                f"val acc {val_score['accuracy']:.3f}, f1 {val_score['macro_f1']:.3f}"
            )

        if args.patience > 0 and wait >= args.patience:
            break

    model.load_state_dict(best_state)
    print(f"best epoch: {best_epoch}, best val f1: {best_f1:.3f}")

    return model


@torch.no_grad()
def predict(model, x, y, meta: pd.DataFrame, id_to_activity: dict[int, str], args, device):
    loader = DataLoader(
        PrefixDataset(x, y),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model.eval()
    rows = []

    for x_batch, lengths, y_batch, indices in loader:
        x_batch = x_batch.to(device)
        lengths = lengths.to(device)

        pred = model(x_batch, lengths).argmax(1).cpu().numpy().tolist()

        for row_id, label, pred_id in zip(indices.tolist(), y_batch.tolist(), pred):
            rows.append({
                **meta.iloc[row_id].to_dict(),
                "predicted_next_activity": id_to_activity[pred_id],
                "is_correct": int(label == pred_id),
            })

    return pd.DataFrame(rows)


def summarize(pred: pd.DataFrame) -> dict[str, float]:
    return {
        "accuracy": pred["is_correct"].mean(),
        "macro_f1": f1_score(
            pred["actual_next_activity"],
            pred["predicted_next_activity"],
            average="macro",
            zero_division=0,
        ),
    }


def prepare_data(trajectories, scaler, kmeans, args, vocab=None):
    sequences = build_activity_sequences(
        trajectories,
        scaler,
        kmeans,
        args.activity_mode,
        args.window_size,
        args.stride,
        args.max_events,
    )
    event_log = build_event_log(sequences)
    x, y, meta, vocab = make_prefix_data(event_log, vocab)

    return event_log, x, y, meta, vocab


def run(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    train_traj = load_trajectories(args.train_hdf5)
    scaler, kmeans = fit_activity_encoder(
        train_traj,
        args.activity_mode,
        args.n_clusters,
        args.window_size,
        args.stride,
        args.seed,
    )

    train_log, train_x, train_y, train_meta, vocab = prepare_data(train_traj, scaler, kmeans, args)
    id_to_activity = {v: k for k, v in vocab.items()}

    print(f"activity mode: {args.activity_mode}")
    print(f"train trajectories: {len(train_traj)}")
    print(f"train events: {len(train_log)}")
    print(f"train prefixes: {len(train_y)}")
    print(f"activity tokens: {len(vocab)}")

    model = train_model(train_x, train_y, len(vocab), args, device)

    joblib.dump(
        {"scaler": scaler, "kmeans": kmeans, "vocab": vocab},
        f"{args.output_dir}/activity_encoder.joblib",
    )
    torch.save(model.state_dict(), f"{args.output_dir}/gru.pt")

    metrics = []

    train_pred = predict(model, train_x, train_y, train_meta, id_to_activity, args, device)
    train_log.to_csv(f"{args.output_dir}/train_event_log.csv", index=False)
    train_meta.to_csv(f"{args.output_dir}/train_prefix_dataset.csv", index=False)
    train_pred.to_csv(f"{args.output_dir}/train_predictions.csv", index=False)

    metrics.append({
        "split": "train_full",
        "num_trajectories": len(train_traj),
        "num_events": len(train_log),
        "num_prefixes": len(train_y),
        "num_activity_tokens": len(vocab),
        **summarize(train_pred),
    })

    if args.eval_hdf5:
        eval_traj = load_trajectories(args.eval_hdf5)
        eval_log, eval_x, eval_y, eval_meta, _ = prepare_data(eval_traj, scaler, kmeans, args, vocab)

        eval_pred = predict(model, eval_x, eval_y, eval_meta, id_to_activity, args, device)
        eval_log.to_csv(f"{args.output_dir}/eval_event_log.csv", index=False)
        eval_meta.to_csv(f"{args.output_dir}/eval_prefix_dataset.csv", index=False)
        eval_pred.to_csv(f"{args.output_dir}/eval_predictions.csv", index=False)

        metrics.append({
            "split": "external_eval",
            "num_trajectories": len(eval_traj),
            "num_events": len(eval_log),
            "num_prefixes": len(eval_y),
            "num_activity_tokens": len(vocab),
            **summarize(eval_pred),
        })

    metrics = pd.DataFrame(metrics)
    metrics.to_csv(f"{args.output_dir}/metrics.csv", index=False)

    print("\nmetrics")
    print(metrics.to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_hdf5", required=True)
    parser.add_argument("--eval_hdf5")
    parser.add_argument("--output_dir", default="results/window_k8")

    parser.add_argument("--activity_mode", choices=["action", "window"], default="window")
    parser.add_argument("--n_clusters", type=int, default=8)
    parser.add_argument("--max_events", type=int)
    parser.add_argument("--window_size", type=int, default=5)
    parser.add_argument("--stride", type=int, default=3)

    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--val_size", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--print_every", type=int, default=10)

    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
