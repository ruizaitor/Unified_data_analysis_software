import os
import numpy as np

import speFormatter.spe as speF
from models.spectral_data import SpectralData
from utils.metadata_utils import consolidate_metadata
from utils.file_classifier import classify_spectral_data
try:
    from parsers.base import BaseSpectrumParser
except ImportError:
    from .base import BaseSpectrumParser


class SpeParser(BaseSpectrumParser):

    @property
    def supported_extensions(self) -> list[str]:
        return ['.SPE']

    def parse_single(self, filepath: str) -> dict:
        """
        Parsea UN archivo .spe.
        
        Returns: 
            dict con keys:
                "wl": 1D array (n_pixels,)
                "I": array con shape variable:
                    - 1D (n_pixels,)              → espectro simple
                    - 2D (n_frames, n_pixels)     → múltiples frames (mapa o cronograma)
                    - 3D (n_frames, height, width) → imagen espectral
                "metadata": dict
        """
        result = speF.get_spectra(filepath)

        metadata = result["Metadata"]
        spectra = np.asarray(result["Spectra"]).squeeze()

        # Wavelengths desde metadata
        if "Wavelengths" in metadata:
            wl = np.asarray(metadata["Wavelengths"])
        else:
            print(f"  {os.path.basename(filepath)}: no 'Wavelengths' en metadata, usando índices")
            wl = np.arange(metadata["Frame Width"])

        return {"wl": wl, "I": spectra, "metadata": metadata}

    def parse_group(self, filepaths: list) -> SpectralData:
        """
        Parsea un grupo de archivos del mismo nombre base.
        Maneja tanto espectros 1D como mapas/cronogramas multi-frame.
        """
        all_wl = []
        all_I = []
        all_metadata = []
        filenames = [os.path.basename(fp) for fp in filepaths]

        for fp in filepaths:
            result = self.parse_single(fp)

            all_wl.append(result["wl"])
            all_I.append(result["I"])

            meta = dict(result["metadata"])
            meta["File Size [bytes]"] = os.path.getsize(fp)
            meta["Source Format"] = ".SPE"
            meta["Number of Files"] = len(filenames)
            meta["Classification"] = classify_spectral_data(
                frame_height=meta["Frame Height"],
                num_frames=meta["Number of Frames"],
                num_files=meta["Number of Files"]
            )
            all_metadata.append(meta)

        # Construir arrays según dimensionalidad
        wl, I = self._stack_data(all_wl, all_I)

        metadata = consolidate_metadata(all_metadata, filepaths)

        return SpectralData(
            wl=wl,
            I=I,
            metadata=metadata,
            filenames=filenames
        )

    def _stack_data(self, all_wl, all_I):
        """
        Apila wavelengths e intensidades según la dimensionalidad.

        Casos:
            - 1 archivo, 1 frame:  wl (n_pixels,), I (n_pixels,)
            - 1 archivo, N frames: wl (n_pixels,), I (n_frames, n_pixels)
            - M archivos, 1 frame: wl (n_pixels, M), I (n_pixels, M)
            - M archivos, N frames: wl (n_pixels,), I (M, n_frames, n_pixels)
        """
        if not all_I:
            return None, None

        first = all_I[0]

        if len(all_I) == 1:
            # Un solo archivo
            return all_wl[0], first

        if first.ndim == 1:
            # Múltiples archivos, cada uno 1D → apilar en columnas
            wl = np.column_stack(all_wl)
            I = np.column_stack(all_I)
            return wl, I

        # Múltiples archivos, cada uno multi-frame → apilar en nueva dimensión
        # Solo si todos tienen el mismo shape
        if all(arr.shape == first.shape for arr in all_I):
            wl = all_wl[0]  # Wavelengths iguales para todos
            I = np.stack(all_I, axis=0)
            return wl, I

        # Shapes diferentes → devolver como lista
        print("  ⚠ Archivos con shapes diferentes, devolviendo como lista")
        return all_wl, all_I