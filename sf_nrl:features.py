"""
Compute persistent homology summaries (basic lifetime histogram / PI) and KDE density.
This module uses ripser and persim (persim.persistence_images) if available.
You can replace with GUDHI if preferred.
"""
import numpy as np
from ripser import ripser
from persim import PersistenceImager
from sklearn.neighbors import KernelDensity

def compute_persistence_lifetimes(coords, maxdim=1, thresh=None):
    """
    coords: (N,3)
    returns: list of diagrams per homology dim (0..maxdim) as arrays of (birth, death)
    """
    if thresh is None:
        thresh = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0))) + 1.0
    res = ripser(coords, maxdim=maxdim, thresh=thresh)
    diagrams = res['dgms']  # list of arrays
    return diagrams

def lifetime_histogram(diagram, n_bins=16, weight_by_life=True):
    """
    diagram: (k,2) birth-death
    returns: 1D histogram of lifetimes (death - birth)
    """
    if len(diagram) == 0:
        return np.zeros(n_bins, dtype=np.float32)
    lifetimes = diagram[:,1] - diagram[:,0]
    # clip negatives (infinite deaths in H0 may appear as inf)
    lifetimes = np.nan_to_num(lifetimes, nan=0.0, posinf=0.0)
    hist, _ = np.histogram(lifetimes, bins=n_bins, range=(0.0, lifetimes.max()+1e-6))
    hist = hist.astype(np.float32)
    if hist.sum() > 0:
        hist = hist / hist.sum()
    return hist

def compute_persistence_image(diagrams, pixel_size=16, spread=1.0):
    """
    Use persim.PersistenceImager to get per-dimension PI; here we flatten/concatenate
    """
    pims = []
    p = PersistenceImager(pixel_size=pixel_size, spread=spread)
    for dgm in diagrams:
        if dgm.size == 0:
            # zero image
            pims.append(np.zeros((pixel_size, pixel_size), dtype=np.float32).ravel())
        else:
            img = p.transform(dgm)
            pims.append(img.ravel().astype(np.float32))
    # concat
    return np.concatenate(pims, axis=0)

def compute_kde_density(coords, bandwidth=2.0):
    """
    Per-point KDE density (isotropic Gaussian kernel). Returns normalized density vector (N,)
    """
    if len(coords) == 0:
        return np.array([])
    kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
    kde.fit(coords)
    logdens = kde.score_samples(coords)
    dens = np.exp(logdens)
    # normalize to 0-1
    dens = (dens - dens.min()) / (dens.max() - dens.min() + 1e-12)
    return dens.astype(np.float32)

# residue-level aggregation helper: we'll compute global diagrams from coords and then per-residue
# simple approach: lifetime histogram globally + per-residue density + optionally distance-to-cycle measures
