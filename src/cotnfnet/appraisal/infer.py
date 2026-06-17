"""Prediction collection over a loader."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader

from cotnfnet.folios.collate import Sample
from cotnfnet.network import CotNfnet


@dataclass
class Collected:
    onset_prob: NDArray[np.float64]
    onset_label: NDArray[np.float64]
    severity_prob: NDArray[np.float64]
    severity_label: NDArray[np.int64]
    decline_pred: NDArray[np.float64]
    decline_label: NDArray[np.float64]


@torch.no_grad()
def collect(model: CotNfnet, loader: DataLoader[Sample], device: torch.device) -> Collected:
    model.eval()
    onset_p, onset_y, sev_p, sev_y, dec_p, dec_y = [], [], [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        prediction, _ = model(batch)
        onset_p.append(prediction.onset_prob().cpu().numpy())
        onset_y.append(batch.onset.cpu().numpy())
        sev_p.append(prediction.severity_prob().cpu().numpy())
        sev_y.append(batch.severity.cpu().numpy())
        dec_p.append(prediction.decline.cpu().numpy())
        dec_y.append(batch.decline.cpu().numpy())
    return Collected(
        onset_prob=np.concatenate(onset_p).astype(np.float64),
        onset_label=np.concatenate(onset_y).astype(np.float64),
        severity_prob=np.concatenate(sev_p).astype(np.float64),
        severity_label=np.concatenate(sev_y).astype(np.int64),
        decline_pred=np.concatenate(dec_p).astype(np.float64),
        decline_label=np.concatenate(dec_y).astype(np.float64),
    )
