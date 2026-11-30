"""PyTorch behavioral entity embedding autoencoder for customers/devices/merchants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from data.generate_synthetic import CHANNELS, MERCHANT_CATEGORIES, REGIONS


class EntityBehaviorAutoencoder(nn.Module):
    """Multi-modal PyTorch autoencoder over categorical entity IDs and continuous tx behavior."""

    def __init__(
        self,
        n_cats: int,
        n_channels: int,
        n_regions: int,
        n_device_buckets: int,
        n_merchant_buckets: int,
        n_cont_features: int,
        embedding_dim: int = 32,
    ) -> None:
        super().__init__()
        self.cat_emb = nn.Embedding(n_cats, 8)
        self.chan_emb = nn.Embedding(n_channels, 4)
        self.reg_emb = nn.Embedding(n_regions, 4)
        self.dev_emb = nn.Embedding(n_device_buckets, 8)
        self.mrc_emb = nn.Embedding(n_merchant_buckets, 8)

        in_dim = 8 + 4 + 4 + 8 + 8 + n_cont_features
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_cont_features),
        )
        self.cat_head = nn.Linear(embedding_dim, n_cats)

    def encode(self, cat_idx: torch.Tensor, cont_x: torch.Tensor) -> torch.Tensor:
        e_cat = self.cat_emb(cat_idx[:, 0])
        e_chan = self.chan_emb(cat_idx[:, 1])
        e_reg = self.reg_emb(cat_idx[:, 2])
        e_dev = self.dev_emb(cat_idx[:, 3])
        e_mrc = self.mrc_emb(cat_idx[:, 4])
        h = torch.cat([e_cat, e_chan, e_reg, e_dev, e_mrc, cont_x], dim=1)
        z = self.encoder(h)
        return nn.functional.normalize(z, p=2, dim=1)

    def forward(
        self,
        cat_idx: torch.Tensor,
        cont_x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode(cat_idx, cont_x)
        recon = self.decoder(z)
        cat_logits = self.cat_head(z)
        return z, recon, cat_logits


@dataclass
class EntityEmbeddingOutput:
    customer_ids: list[str]
    embeddings: np.ndarray
    final_loss: float
    epochs: int
    embedding_dim: int
    model_state_dict: dict[str, Any]


def _stable_bucket(series: pd.Series, n_buckets: int) -> np.ndarray:
    return np.array([hash(str(v)) % n_buckets for v in series], dtype=np.int64)


def prepare_customer_behavior_frame(
    customers_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate behavioral sequence summary per customer for entity embedding training."""
    tx = transactions_df.copy()
    tx["_is_hr"] = tx["merchant_category"].isin(["gambling", "crypto_exchange"]).astype(float)
    tx["_log_amt"] = np.log1p(np.maximum(tx["amount"].astype(float), 0.0))

    # Dominant category/channel/merchant per customer
    tx_sorted = tx.sort_values(["customer_id", "tx_timestamp"])
    tx_agg = tx_sorted.groupby("customer_id", as_index=False).agg(
        tx_count=("tx_id", "count"),
        mean_log_amt=("_log_amt", "mean"),
        max_log_amt=("_log_amt", "max"),
        intl_ratio=("is_international", "mean"),
        high_risk_ratio=("_is_hr", "mean"),
        distinct_devices=("device_id", "nunique"),
        distinct_merchants=("merchant_id", "nunique"),
        last_mcc=("merchant_category", "last"),
        last_channel=("channel", "last"),
        last_merchant=("merchant_id", "last"),
    )

    merged = customers_df[["customer_id", "income_annual", "region", "primary_device_hash"]].merge(
        tx_agg, on="customer_id", how="left"
    )

    merged["log_income"] = np.log1p(np.maximum(merged["income_annual"].astype(float), 0.0))
    for col in [
        "tx_count",
        "mean_log_amt",
        "max_log_amt",
        "intl_ratio",
        "high_risk_ratio",
        "distinct_devices",
        "distinct_merchants",
    ]:
        merged[col] = merged[col].fillna(0.0).astype(float)

    merged["last_mcc"] = merged["last_mcc"].fillna(MERCHANT_CATEGORIES[0])
    merged["last_channel"] = merged["last_channel"].fillna(CHANNELS[0])
    merged["last_merchant"] = merged["last_merchant"].fillna("mrc_none")
    return merged


def train_entity_embeddings(
    customers_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    embedding_dim: int = 32,
    epochs: int = 6,
    batch_size: int = 512,
    seed: int = 42,
) -> EntityEmbeddingOutput:
    """Train the PyTorch EntityBehaviorAutoencoder and extract L2-normalized customer vectors."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    df = prepare_customer_behavior_frame(customers_df, transactions_df)
    cat_map = {c: i for i, c in enumerate(MERCHANT_CATEGORIES)}
    chan_map = {c: i for i, c in enumerate(CHANNELS)}
    reg_map = {r: i for i, r in enumerate(REGIONS)}
    n_dev_buckets = 1024
    n_mrc_buckets = 512

    cat_arr = np.column_stack(
        [
            df["last_mcc"].map(cat_map).fillna(0).to_numpy(dtype=np.int64),
            df["last_channel"].map(chan_map).fillna(0).to_numpy(dtype=np.int64),
            df["region"].map(reg_map).fillna(0).to_numpy(dtype=np.int64),
            _stable_bucket(df["primary_device_hash"], n_dev_buckets),
            _stable_bucket(df["last_merchant"], n_mrc_buckets),
        ]
    )

    cont_cols = [
        "log_income",
        "tx_count",
        "mean_log_amt",
        "max_log_amt",
        "intl_ratio",
        "high_risk_ratio",
        "distinct_devices",
        "distinct_merchants",
    ]
    cont_raw = df[cont_cols].to_numpy(dtype=np.float32)
    mean = cont_raw.mean(axis=0, keepdims=True)
    std = np.where(
        cont_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, cont_raw.std(axis=0, keepdims=True)
    )
    cont_norm = (cont_raw - mean) / std

    cat_t = torch.from_numpy(cat_arr)
    cont_t = torch.from_numpy(cont_norm)
    dataset = TensorDataset(cat_t, cont_t)
    loader = DataLoader(
        dataset, batch_size=min(batch_size, max(16, len(df))), shuffle=True, drop_last=False
    )

    model = EntityBehaviorAutoencoder(
        n_cats=len(MERCHANT_CATEGORIES),
        n_channels=len(CHANNELS),
        n_regions=len(REGIONS),
        n_device_buckets=n_dev_buckets,
        n_merchant_buckets=n_mrc_buckets,
        n_cont_features=len(cont_cols),
        embedding_dim=embedding_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
    mse_loss = nn.MSELoss()
    ce_loss = nn.CrossEntropyLoss()

    model.train()
    final_loss = 0.0
    for _ in range(epochs):
        epoch_loss = 0.0
        steps = 0
        for b_cat, b_cont in loader:
            if len(b_cat) < 2:
                continue  # BatchNorm1d requires batch size >= 2
            optimizer.zero_grad()
            _, recon, cat_logits = model(b_cat, b_cont)
            loss = mse_loss(recon, b_cont) + 0.25 * ce_loss(cat_logits, b_cat[:, 0])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        final_loss = epoch_loss / max(1, steps)

    model.eval()
    all_vecs: list[np.ndarray] = []
    with torch.no_grad():
        eval_loader = DataLoader(dataset, batch_size=2048, shuffle=False)
        for b_cat, b_cont in eval_loader:
            z = model.encode(b_cat, b_cont)
            all_vecs.append(z.cpu().numpy().astype(np.float32))

    embeddings = np.vstack(all_vecs)
    return EntityEmbeddingOutput(
        customer_ids=df["customer_id"].tolist(),
        embeddings=embeddings,
        final_loss=round(float(final_loss), 6),
        epochs=epochs,
        embedding_dim=embedding_dim,
        model_state_dict=model.state_dict(),
    )
