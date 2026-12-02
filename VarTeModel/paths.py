# -*- coding: utf-8 -*-
"""
Shared folder locations for the VarTeModel package.

All paths are anchored to the repository root (the folder that contains
VarTeModel/, Examples/ and gaunt_cache/), so they are the same no matter
which folder a script is run from.

    REPO_ROOT       : the repository root
    GAUNT_CACHE_DIR : where the Gaunt coupling plans (*.npz) are stored.
                      Override with the environment variable
                      VARTEMODEL_GAUNT_CACHE, e.g. to use a large external disk.
    DATA_DIR        : Examples/data, the input data used by the examples
    TE_MAP_DIR      : Examples/data/Elastic_Thickness_Input_Maps (input Te
                      maps and saved Te indicators)
    TECTONICS_DIR   : Examples/data/Tectonics_data
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GAUNT_CACHE_DIR = os.environ.get('VARTEMODEL_GAUNT_CACHE',
                                 os.path.join(REPO_ROOT, 'gaunt_cache'))

DATA_DIR      = os.path.join(REPO_ROOT, 'Examples', 'data')
TE_MAP_DIR    = os.path.join(DATA_DIR, 'Elastic_Thickness_Input_Maps')
TECTONICS_DIR = os.path.join(DATA_DIR, 'Tectonics_data')