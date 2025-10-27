import os
import numpy as np
import torch
from torch.utils.data import Dataset
from .utils import parse_pdb_coords, build_radius_graph
from .features import compute_persistence_lifetimes, lifetime_histogram, compute_kde_density

class ResidueGraphDataset(Dataset):
    """
    Each item: dict with keys:
    - coords: (N,3) float32
    - node_feats: (N, F) float32
    - edge_index: (2, E) int64
    - support_target: (N,) float32  # if available, otherwise None
    - meta: optional
    """
    def __init__(self, pdb_list, labels=None, edge_cutoff=10.0, kde_bw=2.0, pi_bins=16):
        """
        pdb_list: list of pdb file paths
        labels: optional dict mapping pdb basename -> per-residue support targets (np.array Nx)
        """
        self.pdb_list = pdb_list
        self.labels = labels or {}
        self.edge_cutoff = edge_cutoff
        self.kde_bw = kde_bw
        self.pi_bins = pi_bins

    def __len__(self):
        return len(self.pdb_list)

    def __getitem__(self, idx):
        pth = self.pdb_list[idx]
        residues, coords = parse_pdb_coords(pth, atom_name="CA")
        N = len(coords)
        if N == 0:
            raise ValueError(f"No residues parsed from {pth}")
        edge_index = build_radius_graph(coords, cutoff=self.edge_cutoff)
        # global persistent diagrams
        diagrams = compute_persistence_lifetimes(coords, maxdim=1)
        # simple global lifetime histogram for H0 and H1
        h0 = lifetime_histogram(diagrams[0], n_bins=self.pi_bins)
        h1 = lifetime_histogram(diagrams[1], n_bins=self.pi_bins) if len(diagrams) > 1 else np.zeros(self.pi_bins)
        # per residue feature: we broadcast global histograms and append local density and residue type placeholders
        density = compute_kde_density(coords, bandwidth=self.kde_bw)  # N
        # node features: [density, hist(H0), hist(H1)] -> for memory concat broadcast
        hist_concat = np.concatenate([h0, h1]).astype(np.float32)  # H
        node_feats = np.tile(hist_concat[None,:], (N,1))  # N x H
        # add density as extra channel
        node_feats = np.concatenate([node_feats, density[:,None].astype(np.float32)], axis=1)  # N x (H+1)
        # optional: one-hot residue identities (currently omitted to keep simple)
        item = {
            "coords": coords.astype(np.float32),
            "node_feats": node_feats.astype(np.float32),
            "edge_index": edge_index,
            "residues": residues,
            "name": os.path.basename(pth),
        }
        if os.path.basename(pth) in self.labels:
            item["support_target"] = self.labels[os.path.basename(pth)].astype(np.float32)
        else:
            item["support_target"] = None
        return item

def collate_fn(batch):
    """
    Basic collate: returns list-style batch (processing variable-size graphs later)
    """
    return batch
