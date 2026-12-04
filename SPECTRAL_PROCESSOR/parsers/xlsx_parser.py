import os
import re
import numpy as np
import openpyxl
from models.spectral_data import SpectralData
from utils.metadata_utils import consolidate_metadata
from utils.file_classifier import classify_spectral_data
try:
    from parsers.base import BaseSpectrumParser
except ImportError:
    from .base import BaseSpectrumParser

class XLSXParser(BaseSpectrumParser):
    """
    Parser para archivos .xlsx del espectrómetro Avaspec Mini.
    
    Formato esperado:
        Fila 1: Integration Time [msec] | 250     | ...  ← metadata
        Fila 2: Number of Averages      | 125     | ...  ← metadata
        Fila 3: Wavelength [nm]         | Counts  | ...  ← header (keys + units)
        Fila 4: Timestamp               | 0       | ...  ← metadata
        Fila 5: Date/Time               | fecha   | ...  ← metadata
        Fila 6+: 144.567                | 0.153   | ...  ← datos
        
        Nombre de hoja = Instrumento (ej: "7413488SP")
    """

    @property
    def supported_extensions(self) -> list[str]:
        return ['.XLSX', '.XLS']

    def __init__(self):
        self._supported_extensions = ['.XLSX', '.XLS']

    def parse_single(self, filepath: str) -> dict:
        """
        Parsea un único archivo .xlsx.

        Returns:
            dict con keys: 'Metadata', 'Spectra', 'Wavelengths'
        """
        wb = openpyxl.load_workbook(filepath, data_only=True)
        ws = wb.active

        # 1. Extraer metadata (filas 1-5)
        metadata = self._extract_metadata(filepath, ws)

        # 2. Extraer datos (fila 6+)
        wl, spectra = self._extract_data(ws)

        # 3. Añadir campos calculados
        metadata = self._add_calculated_fields(metadata, wl, spectra)

        wb.close()

        return {"wl": wl, "I": spectra, "metadata": metadata}
       

    def parse_group(self, filepaths: list) -> SpectralData:
        """
        Parsea un grupo de archivos del mismo nombre base.
        Devuelve SpectralData con arrays 2D y metadata consolidada.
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
            all_metadata.append(meta)

        # Arrays 2D: (n_points, n_spectra)
        wl = np.column_stack(all_wl) if all_wl else None
        I = np.column_stack(all_I) if all_I else None

        # Metadata consolidada (un dict por grupo)
        metadata = consolidate_metadata(all_metadata, filepaths)
        metadata['Number of Files'] = len(filenames)
        metadata['Classification'] = classify_spectral_data(num_frames=metadata["Number of Frames"], num_files=metadata['Number of Files'])

        return SpectralData(
            wl=wl,
            I=I,
            metadata=metadata,
            filenames=filenames
        )
    # ─────────────────────────────────────────────
    # Extraer metadata (filas 1-5)
    # ─────────────────────────────────────────────

    def _extract_metadata(self, filepath, ws):
        """
        Lee las 5 primeras filas como metadata.
        
        Fila 1: Integration Time [msec] | 250 | 250 | ...
        Fila 2: Number of Averages      | 125 | 125 | ...
        Fila 3: Wavelength [nm]         | Counts | Counts | ...  (header)
        Fila 4: Timestamp               | 0 | 3130856 | ...
        Fila 5: Date/Time               | 09/12/2025 17:19:33 | ...
        """
        metadata = {}

        # Instrumento = nombre de la hoja
        metadata["Instrument"] = ws.title
        metadata["Source Format"] = ".XLSX"
        metadata["File Size [bytes]"] = os.path.getsize(filepath)

        # Filas 1-5: leer key (col A) y valores (cols B+)
        for row in [1, 2, 4, 5]:
            key_cell = ws.cell(row=row, column=1).value
            if key_cell is None:
                continue

            key_str = str(key_cell).strip()

            # Resto de filas: leer valores de todas las columnas
            values = []
            for col in range(2, ws.max_column + 1):
                val = ws.cell(row=row, column=col).value
                if val is not None:
                    values.append(val)

            # Extraer nombre y unidades de la key
            name, units = self._extract_units(key_str)
            final_key = f"{name} [{units}]" if units else name

            # Si todos los valores son iguales → guardar uno solo
            if values and all(v == values[0] for v in values):
                metadata[final_key] = values[0]
            elif values:
                metadata[final_key] = values

        return metadata

    # ─────────────────────────────────────────────
    # Extraer datos (fila 6+)
    # ─────────────────────────────────────────────

    def _extract_data(self, ws):
        """
        Lee datos desde fila 6.
        Columna A → wavelengths
        Columnas B+ → intensidades
        
        Returns:
            wavelengths: np.ndarray (n_pixels,)
            intensities: np.ndarray (n_pixels, n_spectra)
        """
        wavelengths = []
        intensities = []

        for row in range(6, ws.max_row + 1):
            wl = ws.cell(row=row, column=1).value
            if wl is None:
                continue

            wavelengths.append(float(wl))

            row_data = []
            for col in range(2, ws.max_column + 1):
                val = ws.cell(row=row, column=col).value
                if val is not None:
                    row_data.append(float(val))

            intensities.append(row_data)

        return np.array(wavelengths), np.array(intensities)

    # ─────────────────────────────────────────────
    # Campos calculados
    # ─────────────────────────────────────────────

    def _add_calculated_fields(self, metadata, wavelengths, intensities):
        """
        Añade campos calculados equivalentes al SPE parser.
        """
        units = metadata.get("Wavelength Units", "nm")
        n_wl = len(wavelengths)
        n_frames = intensities.shape[1] if intensities.ndim > 1 else 1

        if n_wl > 1:
            initial_wl = float(wavelengths[0])
            final_wl = float(wavelengths[-1])
            central_wl = round((initial_wl + final_wl) / 2, 3)
            resolution = round(abs(float(wavelengths[1] - wavelengths[0])), 6)
        else:
            initial_wl = final_wl = central_wl = resolution = 0.0

        metadata["Frame Width"] = n_wl
        metadata["Number of Frames"] = n_frames
        metadata[f"Central Wavelength [{units}]"] = central_wl
        metadata[f"Range Wavelengths [{units}]"] = [initial_wl, final_wl]
        metadata[f"Resolution [{units}/pixel]"] = resolution
        metadata["Wavelengths"] = wavelengths

        return metadata

    # ─────────────────────────────────────────────
    # Utilidades
    # ─────────────────────────────────────────────

    def _extract_units(self, text: str):
        """
        'Wavelength [nm]'         → ('Wavelength', 'nm')
        'Integration Time [msec]' → ('Integration Time', 'msec')
        'Counts'                  → ('Counts', None)
        """
        if not text:
            return None, None
        match = re.search(r'(\w+)+\s\[(\w+)\]$', text)
        if match:
            return match.group(1).strip(), match.group(2).strip()
        return text.strip(), None