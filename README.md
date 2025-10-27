SF-NRL reference implementation
--------------------------------
Structure:
- sf_nrl/: package code
- example_run.sh: simple start script

Quickstart:
1) create virtualenv, pip install -r requirements.txt
2) edit sf_nrl/config.py to point to your PDB folder / dataset
3) python -m sf_nrl.train --config sf_nrl/config.py

Notes:
- PH backend uses ripser + persim; if you prefer GUDHI，change features.py  PH section。
- example C-alpha level graphs, 10Å cutoff for edges.
