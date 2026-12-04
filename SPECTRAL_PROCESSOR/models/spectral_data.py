from dataclasses import dataclass, field
import numpy as np


@dataclass
class SpectralData:
    """
    Contenedor para un grupo de archivos (mismo nombre base).
    
    wl:        np.ndarray 2D (n_points, n_spectra) — wavelengths
    I:         np.ndarray 2D (n_points, n_spectra) — intensities
    metadata:  dict consolidado del grupo
    filenames: lista ordenada de nombres de archivo
    """
    wl: np.ndarray = None
    I: np.ndarray = None
    metadata: dict = field(default_factory=dict)
    filenames: list = field(default_factory=list)

    def __repr__(self):
        shape = self.I.shape if self.I is not None else "empty"
        n = len(self.filenames)
        return (
            f"SpectralData({n} files, shape={shape}, "
            f"keys={list(self.metadata.keys())})"
        )

