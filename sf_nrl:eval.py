import torch
from torch.utils.data import DataLoader
from .dataset import ResidueGraphDataset, collate_fn
from .models import SFNRLModel
from .config import *
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, pearsonr

def evaluate(checkpoint, pdb_list, labels=None):
    ds = ResidueGraphDataset(pdb_list, labels=labels, edge_cutoff=EDGE_CUTOFF, kde_bw=KDE_BANDWIDTH)
    dl = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=NUM_WORKERS)
    model = SFNRLModel(node_feat_dim=ds[0]["node_feats"].shape[1], hidden_dim=EGNN_HIDDEN, n_layers=NUM_EGNN_LAYERS)
    ck = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(ck["model"])
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in dl:
            for item in batch:
                coords = torch.tensor(item["coords"])
                node_feats = torch.tensor(item["node_feats"])
                edge_index = torch.tensor(item["edge_index"], dtype=torch.long)
                pred_s, _, _ = model(node_feats, coords, edge_index)
                pred = pred_s.cpu().numpy()
                preds.append(pred)
                if item.get("support_target") is not None:
                    trues.append(item["support_target"])
    # flatten and compute metrics if trues exist
    if len(trues) > 0:
        y_pred = np.concatenate(preds)
        y_true = np.concatenate(trues)
        r2 = r2_score(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        try:
            r,p = pearsonr(y_true, y_pred)
        except:
            r,p = (np.nan, np.nan)
        print(f"R2 {r2:.4f} MSE {mse:.6f} Pearson r {r:.4f}")
    else:
        print("No ground-truth targets provided. Only returning predictions.")
    return preds, trues

if __name__ == "__main__":
    import sys
    ckpt = sys.argv[1]
    pdb_dir = sys.argv[2]
    pdbs = [os.path.join(pdb_dir, f) for f in os.listdir(pdb_dir) if f.endswith(".pdb")]
    evaluate(ckpt, pdbs)
