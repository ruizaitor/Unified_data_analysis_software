"""
Parser canónico para archivos Princeton Instruments `.SPE` v2.x y v3.x (`spectral/parsers/spe_parser.py`).

Envuelve la decodificación binaria/XML cerrando limpiamente los descriptores de archivo,
extrae metadatos físicos completos (incluyendo temperatura del detector en SPE2 y SPE3 y
conversión exacta de tiempos de exposición a segundos SI) y emite `CanonicalSpectralRecord`
validados con `CanonicalMetadata` v0.1.
"""

from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
SPECTRAL_PROCESSOR_DIR = ROOT_DIR / "SPECTRAL_PROCESSOR"
if str(SPECTRAL_PROCESSOR_DIR) not in sys.path:
    sys.path.insert(0, str(SPECTRAL_PROCESSOR_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import speFormatter.helperFiles.speHelper as hlp
import speFormatter.spe as speF
from SPECTRAL_PROCESSOR.models.spectral_data import SpectralData
from SPECTRAL_PROCESSOR.parsers.base import BaseSpectrumParser, SourceType
from SPECTRAL_PROCESSOR.parsers.spe_parser import SpeParser as _LegacySpeParser
from spectral.models.canonical_metadata import (
    DataClassification,
    SampleType,
    build_canonical_from_spe,
    extract_replicate_suffix,
    extract_sample_base_name,
)
from spectral.storage.repository import CanonicalSpectralRecord


def _read_spe_safe(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Lee un archivo `.SPE` cerrando explícitamente el descriptor de archivo (`with open(...)`)
    y enriqueciendo la temperatura del sensor si está disponible en la cabecera binaria o XML.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Archivo .SPE no encontrado: {path}")

    raw_bytes = path.read_bytes()
    if len(raw_bytes) < 4100:
        raise ValueError(
            f"Archivo .SPE truncado o corrupto ({len(raw_bytes)} bytes < 4100 bytes de cabecera): {path}"
        )

    spe_version = round(
        float(hlp.from_bytes(raw_bytes, *hlp.SPE_data_frmt_and_loc["SPE Version"])), 1
    )

    if spe_version < 3.0:
        metadata = speF.get_SPE2_metadata(raw_bytes)
        # Extraer temperatura del CCD en cabecera WinSpec v2.x (offset 36, float32)
        det_temp = float(hlp.from_bytes(raw_bytes, "f", 36))
        if np.isfinite(det_temp) and -200.0 <= det_temp <= 100.0 and det_temp != 0.0:
            metadata["Detector Temperature [C]"] = det_temp
    else:
        metadata = speF.get_SPE3_metadata(raw_bytes)
        # Extraer temperatura de lectura del sensor en XML LightField si existe
        try:
            xml_offset = int(
                hlp.from_bytes(raw_bytes, *hlp.SPE_data_frmt_and_loc["XML Metadata"])
            )
            xml_str = raw_bytes[xml_offset:].decode("utf-8", errors="ignore").strip("\x00")
            root = ET.fromstring(xml_str)
            ns = {"exp": "http://www.princetoninstruments.com/experiment/2009"}
            temp_node = root.find(
                ".//exp:Devices/exp:Cameras/exp:Camera//exp:Sensor//exp:Temperature/exp:Reading",
                ns,
            )
            if temp_node is not None and temp_node.text:
                metadata["Detector Temperature [C]"] = float(temp_node.text.strip())
        except Exception:
            pass

    data = speF.get_data_array(
        raw_bytes,
        metadata["Number of Frames"],
        metadata["Frame Width"],
        metadata["Frame Height"],
    )
    return {"Metadata": metadata, "Spectra": data}


class CanonicalSpeParser(BaseSpectrumParser):
    """
    Parser canónico para archivos `.SPE` (Princeton Instruments v2.x y v3.x).
    Mantiene retrocompatibilidad con `BaseSpectrumParser` y añade emisión directa de
    `CanonicalSpectralRecord` validados con `CanonicalMetadata` v0.1.
    """

    def __init__(self) -> None:
        self._supported_extensions = [".SPE"]
        self._legacy = _LegacySpeParser()

    @property
    def supported_extensions(self) -> List[str]:
        return [".SPE"]

    def parse_records(
        self,
        source: Union[str, Path],
        *,
        group_id: Optional[str] = None,
        replicate_index: Optional[int] = None,
        sample_type: Optional[SampleType] = None,
        data_classification: Optional[DataClassification] = None,
        blank_ref: Optional[str] = None,
    ) -> List[CanonicalSpectralRecord]:
        """
        Parsea un archivo `.SPE` y devuelve una lista de `CanonicalSpectralRecord`:
        - Espectro 1D simple (`frame_height == 1, num_frames == 1`): 1 registro 1D (Parquet).
        - Serie 1D multi-frame (`frame_height == 1, num_frames > 1`): `num_frames` registros 1D (Parquet).
        - Imagen 2D o hipercubo 3D (`frame_height > 1`): 1 registro 2D/3D (Zarr).
        """
        path = Path(source)
        raw = _read_spe_safe(path)
        meta_dict = raw["Metadata"]
        spectra_3d = np.asarray(raw["Spectra"])

        if "Wavelengths" in meta_dict:
            wl = np.asarray(meta_dict["Wavelengths"], dtype=np.float64).copy()
        else:
            wl = np.arange(int(meta_dict["Frame Width"]), dtype=np.float64)

        frame_height = int(meta_dict.get("Frame Height", 1))
        num_frames = int(meta_dict.get("Number of Frames", 1))

        # Caso 1: Imagen espectral 2D o hipercubo 3D -> Zarr
        if frame_height > 1:
            cube = spectra_3d.squeeze() if num_frames == 1 else spectra_3d.copy()
            c_meta = build_canonical_from_spe(
                path,
                wl,
                meta_dict,
                replicate_index=replicate_index,
                group_id=group_id,
                sample_type=sample_type,
                data_classification=data_classification,
                blank_ref=blank_ref,
            )
            return [CanonicalSpectralRecord(metadata=c_meta, wl=wl, I=cube)]

        # Caso 2: Espectro 1D multi-frame en un mismo archivo .SPE
        if num_frames > 1:
            records: List[CanonicalSpectralRecord] = []
            cls_type: DataClassification = data_classification or "repetitions"
            meta_single_frame = dict(meta_dict)
            meta_single_frame["Number of Frames"] = 1
            for f_idx in range(num_frames):
                frame_1d = np.asarray(spectra_3d[f_idx, 0, :]).copy()
                c_meta = build_canonical_from_spe(
                    path,
                    wl.copy(),
                    meta_single_frame,
                    replicate_index=f_idx,
                    group_id=group_id,
                    sample_type=sample_type,
                    data_classification=cls_type,
                    blank_ref=blank_ref,
                )
                records.append(
                    CanonicalSpectralRecord(metadata=c_meta, wl=wl.copy(), I=frame_1d)
                )
            return records

        # Caso 3: Espectro 1D simple (1 frame)
        spec_1d = np.asarray(spectra_3d[0, 0, :]).copy()
        c_meta = build_canonical_from_spe(
            path,
            wl,
            meta_dict,
            replicate_index=replicate_index,
            group_id=group_id,
            sample_type=sample_type,
            data_classification=data_classification,
            blank_ref=blank_ref,
        )
        return [CanonicalSpectralRecord(metadata=c_meta, wl=wl, I=spec_1d)]

    def parse_group_records(
        self,
        sources: Sequence[Union[str, Path]],
        *,
        group_id: Optional[str] = None,
        sample_type: Optional[SampleType] = None,
        blank_ref: Optional[str] = None,
    ) -> List[CanonicalSpectralRecord]:
        """
        Parsea un grupo de archivos `.SPE` (ej. `W_lamp_0..7.SPE`) asignando un `group_id` común
        y `data_classification="overlay"` cuando se trata de múltiples archivos 1D.
        """
        if not sources:
            return []
        inferred_group = group_id or extract_sample_base_name(sources[0])
        is_multi_file = len(sources) > 1
        all_records: List[CanonicalSpectralRecord] = []

        for idx, src in enumerate(sources):
            path = Path(src)
            rep_idx = extract_replicate_suffix(path, default=idx)
            recs = self.parse_records(
                path,
                group_id=inferred_group,
                replicate_index=rep_idx,
                sample_type=sample_type,
                data_classification="overlay" if is_multi_file else None,
                blank_ref=blank_ref,
            )
            all_records.extend(recs)
        return all_records

    def parse_single(self, source: SourceType) -> Dict[str, Any]:
        """
        Implementación compatible con `BaseSpectrumParser.parse_single`, incluyendo además
        la clave `'canonical_records'` con los registros validados por Pydantic.
        """
        path = Path(str(source))
        raw = _read_spe_safe(path)
        metadata = raw["Metadata"]
        spectra = np.asarray(raw["Spectra"]).squeeze()
        wl = (
            np.asarray(metadata["Wavelengths"], dtype=np.float64)
            if "Wavelengths" in metadata
            else np.arange(int(metadata["Frame Width"]), dtype=np.float64)
        )
        records = self.parse_records(path)
        return {
            "wl": wl,
            "I": spectra,
            "metadata": metadata,
            "canonical_records": records,
        }

    def parse_group(self, sources: List[SourceType], **kwargs: Any) -> SpectralData:
        """
        Implementación compatible con `BaseSpectrumParser.parse_group` que adjunta
        los metadatos canónicos validados en `sd.metadata["canonical_metadata"]`.
        """
        str_paths = [str(s) for s in sources]
        sd = self._legacy.parse_group(str_paths)
        records = self.parse_group_records([Path(p) for p in str_paths])
        sd.metadata["canonical_metadata"] = [r.metadata for r in records]
        return sd
