"""
Simple EGNN-style layers (residue-level coords + features) and a scalar head that maps node embeddings to [0,1].
This is a compact EGNN implementation adapted for residue graphs.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class EGNNLayer(nn.Module):
    """
    Minimal EGNN layer following the original EGNN paper idea:
    update features with messages that depend on pairwise distances and preserve equivariance for coords.
    Works on dense edges provided by edge_index.
    """
    def __init__(self, in_feats, out_feats):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(in_feats * 2 + 1, out_feats),
            nn.ReLU(),
            nn.Linear(out_feats, out_feats)
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(in_feats + out_feats, out_feats),
            nn.ReLU()
        )
        # coordinate update scalar
        self.coord_mlp = nn.Sequential(
            nn.Linear(out_feats, 1),
            nn.Tanh()  # small updates
        )

    def forward(self, x, coords, edge_index):
        """
        x: (N, F)
        coords: (N, 3)
        edge_index: (2, E)
        """
        row, col = edge_index  # sources->targets (assumes both directions included)
        # compute pairwise relative info
        rel = coords[row] - coords[col]  # (E,3)  -- note orientation
        dist = torch.norm(rel, dim=1, keepdim=True)  # (E,1)
        msg_input = torch.cat([x[row], x[col], dist], dim=1)  # (E, 2F+1)
        m = self.msg_mlp(msg_input)  # (E, out)
        # aggregate messages per target node (col)
        N = x.shape[0]
        aggr = torch.zeros(N, m.size(1), device=x.device)
        aggr = aggr.index_add(0, col, m)
        # update nodes
        new_x = self.node_mlp(torch.cat([x, aggr], dim=1))
        # coordinate updates (equivariant-ish)
        coord_weights = self.coord_mlp(m).squeeze(-1)  # (E,)
        # compute delta coords aggregated per node
        delta = rel * coord_weights.unsqueeze(-1)  # (E,3)
        delta_coords = torch.zeros_like(coords)
        delta_coords = delta_coords.index_add(0, col, delta)  # aggregate into target nodes
        new_coords = coords + delta_coords * 0.01  # scale small
        return new_x, new_coords

class EGNNEncoder(nn.Module):
    def __init__(self, in_feats, hidden_dim=128, n_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(in_feats, hidden_dim)
        self.layers = nn.ModuleList([EGNNLayer(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x, coords, edge_index):
        x = F.relu(self.input_proj(x))
        for l in self.layers:
            x, coords = l(x, coords, edge_index)
        x = self.out_proj(x)
        return x, coords

class SupportHead(nn.Module):
    def __init__(self, in_dim, hidden_dims=[128,64]):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h)); layers.append(nn.ReLU()); prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, node_emb):
        # node_emb: (N, D)
        s = self.mlp(node_emb).squeeze(-1)
        s = torch.sigmoid(s)  # scale [0,1]
        return s

class SFNRLModel(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim=128, n_layers=3):
        super().__init__()
        self.encoder = EGNNEncoder(node_feat_dim, hidden_dim, n_layers)
        self.head = SupportHead(hidden_dim)
    def forward(self, node_feats, coords, edge_index):
        emb, coords = self.encoder(node_feats, coords, edge_index)
        s = self.head(emb)
        return s, emb, coords
