import os
import numpy as np
from Bio import PDB
from math import sqrt
import torch

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parse_pdb_coords(pdb_path, atom_name="CA"):
    """
    Return residues list and numpy array of coordinates (N,3)
    residues: list of (chain_id, res_id, resname)
    coords: np.array Nx3
    """
    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure(os.path.basename(pdb_path), pdb_path)
    coords = []
    residues = []
    for model in structure:
        for chain in model:
            for res in chain:
                # skip hetero etc
                if not PDB.is_aa(res, standard=True):
                    continue
                # attempt CA first
                try:
                    atom = res[atom_name]
                except KeyError:
                    # fallback: first atom
                    atom = next(iter(res.get_atoms()))
                coords.append(atom.get_coord())
                residues.append((chain.id, res.get_id()[1], res.get_resname()))
    coords = np.array(coords, dtype=np.float32)
    return residues, coords

def build_radius_graph(coords, cutoff=10.0):
    """
    Return edges (2, E) for undirected graph between residue indices within cutoff (Å)
    """
    from scipy.spatial import cKDTree
    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=cutoff)
    if len(pairs) == 0:
        return np.zeros((2,0), dtype=np.int64)
    edges = np.array(list(pairs)).T
    # make undirected both directions
    edges = np.concatenate([edges, edges[::-1]], axis=1)
    return edges.astype(np.int64)

def normalize_array(x, eps=1e-8):
    mn = x.min()
    mx = x.max()
    if mx - mn < eps:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

def save_checkpoint(state, path):
    import torch
    torch.save(state, path)
