"""
VarTeModel
==========
Thin-shell elastic loading model with a laterally variable elastic
thickness (Beuthe, 2008), in spherical harmonics.
"""
from .vartemodel import VarTeModel
from .Te_twoval_builder import Te_clm_from_indicator, _sh_gaussian_smooth

__all__ = ['VarTeModel', 'Te_clm_from_indicator', '_sh_gaussian_smooth']