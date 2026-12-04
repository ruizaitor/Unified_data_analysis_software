"""
Parser canónico para archivos `.XLSX` del espectrómetro AvaSpec Mini (`spectral/parsers/xlsx_parser.py`).

Convierte hojas de cálculo multi-espectro en una secuencia de `CanonicalSpectralRecord`
individuales (uno por réplica/columna) con `integration_time_s` en segundos SI,
`axis_id` compartido y metadatos validados con `CanonicalMetadata` v0.1.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SPECTRAL_PROCESSOR_DIR = ROOT_DIR / "SPECTRAL_PROCESSOR"
if str(SPECTRAL_PROCESSOR_DIR) not in sys.path:
    sys.path.insert(0, str(SPECTRAL_PROCESSOR_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from SPECTRAL_PROCESSOR.models.spectral_data import SpectralData
from SPECTRAL_PROCESSOR.parsers.base import BaseSpectrumParser, SourceType
from SPECTRAL_PROCESSOR.parsers.xlsx_parser import XLSXParser as _LegacyXLSXParser
from spectral.models.canonical_metadata import (
    SampleType,
    build_canonical_list_from_xlsx,
    extract_sample_base_name,
)
from spectral.storage.repository import CanonicalSpectralRecord


class CanonicalXLSXParser(BaseSpectrumParser):
    """
    Parser canónico para archivos `.XLSX` / `.XLS` de espectrómetros compactos AvaSpec.
    Desglosa las N columnas de intensidades en N instancias de `CanonicalSpectralRecord`
    que comparten el mismo `axis_id` deduplicado.
    """

    def __init__(self) -> None:
        self._supported_extensions = [".XLSX", ".XLS"]
        self._legacy = _LegacyXLSXParser()

    @property
    def supported_extensions(self) -> List[str]:
        return [".XLSX", ".XLS"]

    def parse_records(
        self,
        source: Union[str, Path],
        *,
        group_id: Optional[str] = None,
        sample_type: Optional[SampleType] = None,
        blank_ref: Optional[str] = None,
    ) -> List[CanonicalSpectralRecord]:
        """
        Parsea un archivo `.XLSX` y emite una lista de `CanonicalSpectralRecord` (uno por
        cada columna/réplica en la hoja), preservando las intensidades `float64` exactas.
        """
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Archivo .XLSX no encontrado: {path}")

        parsed = self._legacy.parse_single(str(path))
        wl = np.asarray(parsed["wl"], dtype=np.float64)
        intensities = np.asarray(parsed["I"], dtype=np.float64)
        raw_meta = parsed["metadata"]

        metas = build_canonical_list_from_xlsx(
            path,
            wl,
            intensities,
            raw_meta,
            group_id=group_id,
            sample_type=sample_type,
            blank_ref=blank_ref,
        )

        records: List[CanonicalSpectralRecord] = []
        if intensities.ndim == 1:
            records.append(
                CanonicalSpectralRecord(
                    metadata=metas[0],
                    wl=wl.copy(),
                    I=intensities.copy(),
                )
            )
        else:
            for idx, c_meta in enumerate(metas):
                col_1d = np.array(intensities[:, idx], dtype=np.float64, copy=True)
                records.append(
                    CanonicalSpectralRecord(
                        metadata=c_meta,
                        wl=wl.copy(),
                        I=col_1d,
                    )
                )
        return records

    def parse_group_records(
        self,
        sources: Sequence[Union[str, Path]],
        *,
        group_id: Optional[str] = None,
        sample_type: Optional[SampleType] = None,
        blank_ref: Optional[str] = None,
    ) -> List[CanonicalSpectralRecord]:
        if not sources:
            return []
        inferred_group = group_id or extract_sample_base_name(sources[0])
        all_records: List[CanonicalSpectralRecord] = []
        for src in sources:
            all_records.extend(
                self.parse_records(
                    src,
                    group_id=inferred_group,
                    sample_type=sample_type,
                    blank_ref=blank_ref,
                )
            )
        return all_records

    def parse_single(self, source: SourceType) -> Dict[str, Any]:
        path = Path(str(source))
        res = self._legacy.parse_single(str(path))
        res["canonical_records"] = self.parse_records(path)
        return res

    def parse_group(self, sources: List[SourceType], **kwargs: Any) -> SpectralData:
        str_paths = [str(s) for s in sources]
        sd = self._legacy.parse_group(str_paths)
        records = self.parse_group_records([Path(p) for p in str_paths])
        sd.metadata["canonical_metadata"] = [r.metadata for r in records]
        return sd
