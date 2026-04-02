"""
Compatibility layer for NumPy 2.0+ with pyannote.audio
"""
import numpy as np
import sys

# Add NaN attribute to numpy if it doesn't exist (for NumPy 2.0+)
if not hasattr(np, 'NaN'):
    np.NaN = np.nan
    print("Added NumPy compatibility layer for pyannote.audio")