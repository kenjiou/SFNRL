#!/bin/bash
# setup
python -m pip install -r requirements.txt
# edit config.py to point to your PDBs
python -m sf_nrl.train
# after training:
# python -m sf_nrl.eval outputs/checkpoints/epoch_120.pt /path/to/test/pdbs
