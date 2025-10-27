# simple config - edit paths and key hyperparams here
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_DIR = "/path/to/pdbs"          # folder with PDB files or processed residue npz
OUT_DIR = "./outputs"
CHECKPOINT_DIR = os.path.join(OUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUT_DIR, "logs")

# Data processing
EDGE_CUTOFF = 10.0   # Å for residue graph edges
KDE_BANDWIDTH = 2.0  # Å, sigma for KDE

# Persistence image
PI_BINS = (16, )     # simple 1D lifetime histogram; adapt as needed

# Model
NODE_FEATURE_DIM = 32
EGNN_HIDDEN = 128
NUM_EGNN_LAYERS = 3
SUPPORT_HEAD_HIDDEN = [128, 64]

# Training
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
BATCH_SIZE = 8
LR = 1e-3
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 120
SEED = 42

# Misc
NUM_WORKERS = 4
