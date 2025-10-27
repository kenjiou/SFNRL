import os
import argparse
import torch
from torch.utils.data import DataLoader
from .config import *
from .utils import set_seed, save_checkpoint
from .dataset import ResidueGraphDataset, collate_fn
from .models import SFNRLModel

import numpy as np
from tqdm import tqdm

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    return p.parse_args()

def simple_loss(pred, target, mask=None):
    # pred, target: per-node arrays
    if mask is None:
        mask = target is not None
    # choose MSE if target available
    return torch.nn.functional.mse_loss(pred, target)

def train():
    set_seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    # example: read PDB paths from a dir
    pdbs = [os.path.join(DATA_DIR, f) for f in os.listdir(DATA_DIR) if f.endswith(".pdb")]
    ds = ResidueGraphDataset(pdbs, edge_cutoff=EDGE_CUTOFF, kde_bw=KDE_BANDWIDTH, pi_bins=16)
    dl = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate_fn, num_workers=NUM_WORKERS)
    model = SFNRLModel(node_feat_dim=ds[0]["node_feats"].shape[1], hidden_dim=EGNN_HIDDEN, n_layers=NUM_EGNN_LAYERS)
    device = DEVICE
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_val = 1e9

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        pbar = tqdm(dl, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for batch in pbar:
            # batch is a list of graphs (batch_size entries); here we do per-item update for simplicity
            for item in batch:
                coords = torch.tensor(item["coords"], device=device)
                node_feats = torch.tensor(item["node_feats"], device=device)
                edge_index = torch.tensor(item["edge_index"], dtype=torch.long, device=device)
                if edge_index.size == 0:
                    edge_index = edge_index.reshape(2,0)
                # to match models we want row,col indices as 1D arrays
                # if numpy array, convert
                if isinstance(edge_index, torch.Tensor) and edge_index.numel() == 0:
                    edge_index = torch.zeros((2,0), dtype=torch.long, device=device)
                pred_s, _, _ = model(node_feats, coords, edge_index)
                # target
                if item.get("support_target") is not None:
                    target = torch.tensor(item["support_target"], dtype=torch.float32, device=device)
                else:
                    # weak surrogate: use density last column in node_feats as pseudo-target (training label fallback)
                    target = node_feats[:,-1]
                loss = torch.nn.functional.mse_loss(pred_s, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += loss.item()
            pbar.set_postfix({"loss": total_loss})
        avg_loss = total_loss / max(1, len(pdbs))
        print(f"Epoch {epoch+1} avg loss {avg_loss:.6f}")
        # checkpoint
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch+1}.pt")
        save_checkpoint({"epoch": epoch+1, "model": model.state_dict(), "opt": opt.state_dict()}, ckpt_path)

if __name__ == "__main__":
    train()
