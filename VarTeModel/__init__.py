"""
VarTeModel
==========
Thin-shell elastic loading model with a laterally variable elastic
thickness (Beuthe, 2008), in spherical harmonics.
"""
from .paths import (REPO_ROOT, GAUNT_CACHE_DIR, DATA_DIR,
                    TE_MAP_DIR, TECTONICS_DIR)
from .vartemodel import VarTeModel
from .Te_twoval_builder import (build_Te_indicator, Te_clm_from_indicator,
                                save_Te_indicator, load_Te_indicator,
                                _sh_gaussian_smooth)

__all__ = ['VarTeModel',
           'build_Te_indicator', 'Te_clm_from_indicator',
           'save_Te_indicator', 'load_Te_indicator', '_sh_gaussian_smooth',
           'REPO_ROOT', 'GAUNT_CACHE_DIR', 'DATA_DIR',
           'TE_MAP_DIR', 'TECTONICS_DIR']