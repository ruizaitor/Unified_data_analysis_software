"""
Esquema canónico congelado de metadatos espectroscópicos (v0.1 · Espectroscopía Óptica).

Cumple las reglas inquebrantables de seguridad de datos de `docs/architecture.md` y `docs/agents.md`:
1. Identificación determinista e idempotente (`checksum`, `spectrum_id`, `group_id`, `axis_id`).
2. Unión discriminada `instrument_params` por `instrument_type` (`OpticalParams` en v1;
   preparada para `QuadrupoleParams` y `ToFParams` en v2 sin migrar el núcleo).
3. Unidades SI explícitas en los nombres de campo (`integration_time_s`, `central_wavelength_nm`,
   `grating_l_mm`, `detector_temp_c`, `slit_width_um`).
4. Prohibición de valores centinela (`0`, `-1`, `""`) para datos ausentes; uso estricto de `Optional[T] = None`.
"""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import (
     Annotated,
    Any,
    BinaryIO,
    Dict,
    Literal,
    Optional,
    Sequence,
    Union,
)

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    field_validator,
    model_validator,
)

SCHEMA_VERSION: str = "0.1.0"
PARSER_VERSION: str = "0.1.0"

InstrumentTypeV1 = Literal["spe_princeton", "avaspec_xlsx"]
SampleType = Literal["sample", "blank", "dark", "calibration_lamp"]
AxisType = Literal["wavelength", "wavenumber", "energy", "mass_charge", "time"]
AxisUnit = Literal["nm", "cm-1", "eV", "u", "s"]
IntensityUnit = Literal["counts", "cps", "absorbance", "transmittance", "relative"]
DataClassification = Literal[
    "single",
    "overlay",
    "repetitions",
    "chronogram",
    "spectral_image",
    "spectral_image_repetitions",
]
StorageTarget = Literal["parquet", "zarr"]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ──────────────────────────────────────────────────────────────────────────────
# Funciones deterministas e idempotentes de identificación y hashing
# ──────────────────────────────────────────────────────────────────────────────


def compute_checksum(source: Union[str, Path, bytes, bytearray, memoryview, BinaryIO]) -> str:
    """
    Calcula el digest SHA-256 (64 caracteres hex en minúsculas) del archivo o buffer crudo.
    Jamás modifica el archivo origen; si recibe un stream posicionable, restaura el puntero.
    """
    hasher = hashlib.sha256()

    if isinstance(source, (bytes, bytearray, memoryview)):
        hasher.update(source)
        return hasher.hexdigest()

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Archivo crudo no encontrado para checksum: {path}")
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    if hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") and hasattr(source, "seek") else None
        try:
            if pos is not None:
                source.seek(0)
            for chunk in iter(lambda: source.read(65536), b""):
                if isinstance(chunk, str):
                    chunk = chunk.encode("utf-8")
                hasher.update(chunk)
        finally:
            if pos is not None:
                source.seek(pos)
        return hasher.hexdigest()

    raise TypeError(f"Tipo de fuente no soportado para compute_checksum: {type(source)!r}")


def compute_spectrum_id(checksum: str, replicate_index: int = 0) -> str:
    """
    Calcula el identificador determinista e idempotente `spectrum_id` a partir del
    hash SHA-256 del archivo crudo (`checksum`) y su índice de réplica/frame (`replicate_index`).
    """
    if not isinstance(checksum, str):
        raise TypeError("checksum debe ser un string SHA-256 hexadecimal.")
    norm_checksum = checksum.strip().lower()
    if not _SHA256_RE.match(norm_checksum):
        raise ValueError(
            f"checksum inválido (se esperaban 64 caracteres hex SHA-256): {checksum!r}"
        )
    if not isinstance(replicate_index, int) or isinstance(replicate_index, bool) or replicate_index < 0:
        raise ValueError(f"replicate_index debe ser un entero >= 0, recibido: {replicate_index!r}")

    payload = f"{norm_checksum}:{replicate_index}".encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def compute_axis_id(wl: Union[np.ndarray, Sequence[float]]) -> str:
    """
    Calcula el identificador determinista e idempotente `axis_id` como el hash SHA-256
    de los bytes normalizados (`float64` little-endian `<f8`, sin `-0.0`) del vector 1D `wl`.
    No muta el array de entrada.
    """
    arr = np.asarray(wl, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"El eje espectral 'wl' debe ser 1D, recibido shape={arr.shape}.")
    if arr.size < 1:
        raise ValueError("El eje espectral 'wl' no puede estar vacío.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("El eje espectral 'wl' contiene valores no finitos (NaN o Inf).")

    # Normalizar -0.0 a +0.0 en una copia nueva en orden little-endian (<f8)
    normalized = np.array(arr, dtype="<f8", copy=True, order="C")
    normalized[normalized == 0.0] = 0.0
    return hashlib.sha256(normalized.tobytes()).hexdigest()


def extract_sample_base_name(filename_or_path: Union[str, Path]) -> str:
    """
    Extrae el nombre base de muestra eliminando la extensión y el sufijo numérico de réplica.
    Ejemplo: 'W_lamp_0.SPE' -> 'W_lamp', 'Gain5.SPE' -> 'Gain5', 'blanco.xlsx' -> 'blanco'.
    """
    stem = Path(filename_or_path).stem
    match = re.match(r"^(.+?)(?:[_\-\.\s]\d+)+$", stem)
    if match:
        return match.group(1)
    return stem


def extract_replicate_suffix(filename_or_path: Union[str, Path], default: int = 0) -> int:
    """
    Extrae el índice de réplica del sufijo numérico separado por '_' o '-' si existe.
    Ejemplo: 'W_lamp_3.SPE' -> 3, 'Gain5.SPE' -> 0.
    """
    stem = Path(filename_or_path).stem
    match = re.match(r"^.+?[_\-](\d+)$", stem)
    if match:
        return int(match.group(1))
    return default


def infer_sample_type(sample_name: str) -> SampleType:
    """
    Infiere el tipo de muestra canónico a partir del nombre del archivo/muestra.
    """
    lower = sample_name.strip().lower()
    if any(tok in lower for tok in ("blanco", "blank", "ref_blank")):
        return "blank"
    if any(tok in lower for tok in ("dark", "oscuridad", "fondo_oscuro")):
        return "dark"
    if any(tok in lower for tok in ("lamp", "lampara", "lámpara", "cal_lamp", "hg_ar", "near")):
        return "calibration_lamp"
    return "sample"


# ──────────────────────────────────────────────────────────────────────────────
# Parámetros físicos por tipo de instrumento (Unión Discriminada v1 -> v2)
# ──────────────────────────────────────────────────────────────────────────────


class OpticalParams(BaseModel):
    """
    Parámetros físicos de adquisición para Espectroscopía Óptica (v1: Princeton .SPE y AvaSpec .XLSX).
    Prohíbe valores centinela (0, -1, "") para datos ausentes: usa `Optional[T] = None`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    instrument_type: InstrumentTypeV1
    integration_time_s: Optional[float] = Field(
        default=None,
        description="Tiempo de integración/exposición en segundos (SI).",
    )
    accumulations: Optional[int] = Field(
        default=None,
        description="Número de acumulaciones o promedios por espectro (>= 1).",
    )
    grating_l_mm: Optional[float] = Field(
        default=None,
        description="Densidad de la red de difracción en líneas por milímetro (l/mm).",
    )
    central_wavelength_nm: Optional[float] = Field(
        default=None,
        description="Longitud de onda central configurada o derivada en nanómetros (nm).",
    )
    analog_gain: Optional[str] = Field(
        default=None,
        description="Ganancia analógica del detector (ej. '1', '5', '150', 'High').",
    )
    em_gain: Optional[int] = Field(
        default=None,
        description="Ganancia multiplicadora de electrones (EMCCD) (>= 1).",
    )
    detector_temp_c: Optional[float] = Field(
        default=None,
        description="Temperatura del detector en grados Celsius (°C). Puede ser negativa.",
    )
    slit_width_um: Optional[float] = Field(
        default=None,
        description="Ancho de rendija de entrada en micrómetros (µm).",
    )
    laser_wavelength_nm: Optional[float] = Field(
        default=None,
        description="Longitud de onda de línea láser de excitación/referencia en nanómetros (nm).",
    )
    background_correction: Optional[bool] = Field(
        default=None,
        description="Indica si la corrección de fondo en línea estaba activa durante la captura.",
    )
    detector_name: Optional[str] = Field(
        default=None,
        description="Nombre o identificador del sensor/espectrómetro (ej. '7413488SP', 'CCD_50').",
    )

    @field_validator(
        "integration_time_s",
        "grating_l_mm",
        "central_wavelength_nm",
        "slit_width_um",
        "laser_wavelength_nm",
        mode="before",
    )
    @classmethod
    def _validate_positive_float_no_sentinel(cls, v: Any, info: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError(f"'{info.field_name}' no acepta booleanos.")
        val = float(v)
        if not np.isfinite(val):
            raise ValueError(f"'{info.field_name}' debe ser un número finito, recibido: {v!r}")
        if val <= 0.0:
            raise ValueError(
                f"Valor centinela o no positivo prohibido en '{info.field_name}' ({val}). "
                "Use None para representar datos ausentes."
            )
        return val

    @field_validator("accumulations", "em_gain", mode="before")
    @classmethod
    def _validate_positive_int_no_sentinel(cls, v: Any, info: Any) -> Optional[int]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError(f"'{info.field_name}' no acepta booleanos.")
        val = int(v)
        if val <= 0:
            raise ValueError(
                f"Valor centinela o no positivo prohibido en '{info.field_name}' ({val}). "
                "Use None para representar datos ausentes."
            )
        return val

    @field_validator("detector_temp_c", mode="before")
    @classmethod
    def _validate_detector_temp(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("'detector_temp_c' no acepta booleanos.")
        val = float(v)
        if not np.isfinite(val):
            raise ValueError(f"'detector_temp_c' debe ser finito, recibido: {v!r}")
        if val < -273.15:
            raise ValueError(f"'detector_temp_c' inferior al cero absoluto ({val} °C).")
        return val

    @field_validator("analog_gain", "detector_name", mode="before")
    @classmethod
    def _validate_non_empty_string_no_sentinel(cls, v: Any, info: Any) -> Optional[str]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError(f"'{info.field_name}' no acepta booleanos.")
        text = str(v).strip()
        if text in ("", "-1", "0", "None", "null", "N/A"):
            raise ValueError(
                f"Valor centinela o vacío prohibido en '{info.field_name}' ({v!r}). "
                "Use None para representar datos ausentes."
            )
        return text


def _discriminate_instrument_params(v: Any) -> Optional[str]:
    if isinstance(v, dict):
        return v.get("instrument_type")
    return getattr(v, "instrument_type", None)


# Unión discriminada extensible: en v2 se añaden Annotated[QuadrupoleParams, Tag("quadrupole_ms")]
# y Annotated[ToFParams, Tag("tof_ms")] sin alterar el núcleo de CanonicalMetadata.
InstrumentParamsUnion = Annotated[
    Union[
        Annotated[OpticalParams, Tag("spe_princeton")],
        Annotated[OpticalParams, Tag("avaspec_xlsx")],
    ],
    Discriminator(_discriminate_instrument_params),
]


# ──────────────────────────────────────────────────────────────────────────────
# Modelo Canónico Principal: CanonicalMetadata v0.1
# ──────────────────────────────────────────────────────────────────────────────


class CanonicalMetadata(BaseModel):
    """
    Contrato canónico congelado (v0.1) para cualquier espectro o imagen espectral ingerida.
    Inmutable (`frozen=True`) y libre de acoplamientos con UI o frameworks de visualización.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # 1. Identificación
    spectrum_id: str = Field(
        ...,
        description="Identificador único determinista SHA-256(checksum + ':' + replicate_index).",
    )
    group_id: str = Field(
        ...,
        min_length=1,
        description="Identificador del grupo experimental o serie de adquisiciones.",
    )
    sample_name: str = Field(
        ...,
        min_length=1,
        description="Nombre limpio de la muestra o experimento.",
    )
    replicate_index: int = Field(
        default=0,
        ge=0,
        description="Índice 0-based de réplica o espectro dentro del archivo/grupo.",
    )
    sample_type: SampleType = Field(
        default="sample",
        description="Rol analítico de la medición (sample, blank, dark, calibration_lamp).",
    )
    instrument_type: InstrumentTypeV1 = Field(
        ...,
        description="Tipo de instrumento origen (discriminador de instrument_params).",
    )

    # 2. Bloque de condiciones físicas (Unión discriminada por instrument_type)
    instrument_params: InstrumentParamsUnion = Field(
        ...,
        description="Parámetros físicos específicos del instrumento (OpticalParams en v1).",
    )

    # 3. Eje espectral explícito
    axis_id: str = Field(
        ...,
        description="Hash SHA-256 de los bytes float64 normalizados del vector de eje real.",
    )
    axis_type: AxisType = Field(
        default="wavelength",
        description="Magnitud física del eje primario.",
    )
    axis_unit: AxisUnit = Field(
        default="nm",
        description="Unidad física del eje primario.",
    )
    intensity_unit: IntensityUnit = Field(
        default="counts",
        description="Unidad física de la intensidad medida.",
    )
    axis_min: float = Field(
        ...,
        description="Valor mínimo del eje espectral.",
    )
    axis_max: float = Field(
        ...,
        description="Valor máximo del eje espectral.",
    )
    axis_points: int = Field(
        ...,
        ge=1,
        description="Número total de puntos discretos en el eje espectral.",
    )
    axis_resolution: Optional[float] = Field(
        default=None,
        description="Resolución media nominal por píxel (solo informativa; no sustituye a axis_id).",
    )

    # 4. Dimensiones del detector y clasificación
    frame_width: int = Field(
        ...,
        ge=1,
        description="Número de píxeles horizontales (dispersión espectral).",
    )
    frame_height: int = Field(
        default=1,
        ge=1,
        description="Número de píxeles verticales (1 para espectro 1D, >1 para imagen espectral).",
    )
    num_frames: int = Field(
        default=1,
        ge=1,
        description="Número de frames/exposiciones contenidas en este registro.",
    )
    data_classification: DataClassification = Field(
        default="single",
        description="Clasificación estructural de la medición.",
    )

    # 5. Trazabilidad e inmutabilidad
    source_file: str = Field(
        ...,
        min_length=1,
        description="Nombre o ruta relativa del archivo crudo inmutable de origen.",
    )
    acquisition_time: Optional[datetime] = Field(
        default=None,
        description="Fecha y hora de adquisición en formato ISO 8601.",
    )
    checksum: str = Field(
        ...,
        description="Hash SHA-256 (64 hex chars) del archivo crudo completo.",
    )
    blank_ref: Optional[str] = Field(
        default=None,
        description="spectrum_id del blanco o corriente de oscuridad asociado (opcional).",
    )
    schema_version: str = Field(
        default=SCHEMA_VERSION,
        min_length=1,
        description="Versión del esquema CanonicalMetadata.",
    )
    parser_version: str = Field(
        default=PARSER_VERSION,
        min_length=1,
        description="Versión del parser que generó el registro.",
    )
    extra: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadatos auxiliares específicos del archivo no cubiertos por el esquema troncal.",
    )

    @property
    def storage_target(self) -> StorageTarget:
        """
        Regla de almacenamiento v1:
        - Espectros 1D y réplicas (`frame_height == 1`) -> Apache Parquet
        - Imágenes espectrales 2D e hipercubos 3D (`frame_height > 1`) -> Zarr
        """
        return "zarr" if self.frame_height > 1 else "parquet"

    @model_validator(mode="before")
    @classmethod
    def _sync_instrument_type_before(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        copied = dict(data)
        top_type = copied.get("instrument_type")
        params = copied.get("instrument_params")

        if isinstance(params, dict) and "instrument_type" not in params and top_type is not None:
            params_copy = dict(params)
            params_copy["instrument_type"] = top_type
            copied["instrument_params"] = params_copy
        elif top_type is None and params is not None:
            inferred = (
                params.get("instrument_type")
                if isinstance(params, dict)
                else getattr(params, "instrument_type", None)
            )
            if inferred is not None:
                copied["instrument_type"] = inferred
        return copied

    @field_validator("checksum", "spectrum_id", "axis_id", mode="before")
    @classmethod
    def _validate_sha256_hex(cls, v: Any, info: Any) -> str:
        if not isinstance(v, str):
            raise ValueError(f"'{info.field_name}' debe ser un string SHA-256 hexadecimal.")
        norm = v.strip().lower()
        if not _SHA256_RE.match(norm):
            raise ValueError(
                f"'{info.field_name}' inválido: se esperaban 64 caracteres hex SHA-256, recibido {v!r}"
            )
        return norm

    @field_validator("blank_ref", mode="before")
    @classmethod
    def _validate_blank_ref(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("'blank_ref' debe ser None o un string SHA-256.")
        norm = v.strip()
        if norm in ("", "0", "-1", "None", "null"):
            raise ValueError(
                f"Valor centinela prohibido en 'blank_ref' ({v!r}). Use None cuando no exista referencia."
            )
        return norm

    @field_validator("axis_resolution", mode="before")
    @classmethod
    def _validate_axis_resolution(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("'axis_resolution' no acepta booleanos.")
        val = float(v)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"Valor centinela o no positivo prohibido en 'axis_resolution' ({v!r}). Use None."
            )
        return val

    @field_validator("axis_min", "axis_max", mode="before")
    @classmethod
    def _validate_finite_bounds(cls, v: Any, info: Any) -> float:
        if isinstance(v, bool) or v is None:
            raise ValueError(f"'{info.field_name}' requiere un float finito.")
        val = float(v)
        if not np.isfinite(val):
            raise ValueError(f"'{info.field_name}' debe ser finito, recibido: {v!r}")
        return val

    @model_validator(mode="after")
    def _validate_consistency(self) -> CanonicalMetadata:
        if self.instrument_type != self.instrument_params.instrument_type:
            raise ValueError(
                f"Discrepancia entre instrument_type={self.instrument_type!r} e "
                f"instrument_params.instrument_type={self.instrument_params.instrument_type!r}"
            )
        if self.axis_max < self.axis_min:
            raise ValueError(
                f"axis_max ({self.axis_max}) no puede ser menor que axis_min ({self.axis_min})."
            )
        expected_spectrum_id = compute_spectrum_id(self.checksum, self.replicate_index)
        if self.spectrum_id != expected_spectrum_id:
            raise ValueError(
                f"spectrum_id ({self.spectrum_id}) no coincide con el hash determinista "
                f"esperado ({expected_spectrum_id}) para checksum={self.checksum} y "
                f"replicate_index={self.replicate_index}."
            )
        return self


# ──────────────────────────────────────────────────────────────────────────────
# Constructores adaptadores desde diccionarios de SpeParser y XLSXParser
# ──────────────────────────────────────────────────────────────────────────────


def _parse_optional_datetime(raw_dt: Any) -> Optional[datetime]:
    if raw_dt is None:
        return None
    if isinstance(raw_dt, datetime):
        return raw_dt
    text = str(raw_dt).strip()
    if not text or text in ("0", "-1", "error"):
        return None
    # Soportar timestamps con 7 decimales de fracción de segundo (LightField XML)
    text_iso = re.sub(r"\.(\d{6})\d+([+-]\d{2}:\d{2}|Z)$", r".\1\2", text)
    try:
        return datetime.fromisoformat(text_iso)
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            try:
                return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
    return None


def build_canonical_from_spe(
    filepath: Union[str, Path],
    wl: np.ndarray,
    raw_meta: Dict[str, Any],
    *,
    replicate_index: Optional[int] = None,
    group_id: Optional[str] = None,
    sample_type: Optional[SampleType] = None,
    data_classification: Optional[DataClassification] = None,
    blank_ref: Optional[str] = None,
) -> CanonicalMetadata:
    """
    Construye y valida una instancia de `CanonicalMetadata` v0.1 a partir de los datos
    extraídos de un fichero `.SPE` (v2.x o v3.x) sin modificar el fichero origen.
    """
    path = Path(filepath)
    checksum = compute_checksum(path)
    sample_name = extract_sample_base_name(path)
    rep_idx = replicate_index if replicate_index is not None else extract_replicate_suffix(path, 0)
    grp_id = group_id if group_id is not None else sample_name
    s_type = sample_type if sample_type is not None else infer_sample_type(sample_name)

    spe_version = float(raw_meta.get("SPE Version", 2.2))

    # Conversión de tiempo de exposición a segundos (SI)
    integration_time_s: Optional[float] = None
    if "Exposition Time [s]" in raw_meta and raw_meta["Exposition Time [s]"] is not None:
        val_s = float(raw_meta["Exposition Time [s]"])
        integration_time_s = val_s if val_s > 0 else None
    else:
        # SPE 3.0 LightField almacena ExposureTime en milisegundos en el XML
        for k, v in raw_meta.items():
            if k.startswith("Exposition Time") and v is not None:
                raw_val = float(v)
                if raw_val > 0:
                    if spe_version >= 3.0 or "[ms]" in k or "[µs]" in k:
                        # En SPE3 ShutterTiming/ExposureTime está en ms
                        integration_time_s = raw_val / 1000.0
                    else:
                        integration_time_s = raw_val
                break

    # Ganancia analógica y ganancia EM
    raw_gain = raw_meta.get("Gain")
    analog_gain: Optional[str] = None
    em_gain: Optional[int] = None
    if raw_gain is not None:
        gain_str = str(raw_gain).strip()
        m_gain = re.match(r"^(.+?)\s*\(EM:\s*(\d+)\)$", gain_str)
        if m_gain:
            analog_gain = m_gain.group(1).strip() or None
            em_val = int(m_gain.group(2))
            em_gain = em_val if em_val > 0 else None
        elif gain_str not in ("", "0", "-1"):
            analog_gain = gain_str

    # Red de difracción (l/mm)
    raw_grating = raw_meta.get("Grating [l/mm]")
    grating_l_mm: Optional[float] = None
    if isinstance(raw_grating, (int, float)) and float(raw_grating) > 0:
        grating_l_mm = float(raw_grating)

    # Longitud de onda central y láser (filtrando centinela 0.0)
    central_wl: Optional[float] = None
    laser_wl: Optional[float] = None
    for k, v in raw_meta.items():
        if k.startswith("Central Wavelength") and v is not None and float(v) > 0:
            central_wl = float(v)
        elif k.startswith("Laser Wavelength") and v is not None and float(v) > 0:
            laser_wl = float(v)

    accum_raw = raw_meta.get("Accumulations")
    accumulations = int(accum_raw) if accum_raw is not None and int(accum_raw) > 0 else None

    ccd_raw = raw_meta.get("CCD")
    detector_name: Optional[str] = None
    if ccd_raw is not None:
        detector_name = f"CCD_{ccd_raw}" if isinstance(ccd_raw, int) else str(ccd_raw).strip()

    bg_corr = raw_meta.get("Background Correction")
    background_correction = bool(bg_corr) if isinstance(bg_corr, bool) else None

    # Temperatura del detector si está disponible
    det_temp = raw_meta.get("Detector Temperature [C]")
    detector_temp_c = float(det_temp) if det_temp is not None else None

    optical_params = OpticalParams(
        instrument_type="spe_princeton",
        integration_time_s=integration_time_s,
        accumulations=accumulations,
        grating_l_mm=grating_l_mm,
        central_wavelength_nm=central_wl,
        analog_gain=analog_gain,
        em_gain=em_gain,
        detector_temp_c=detector_temp_c,
        slit_width_um=None,
        laser_wavelength_nm=laser_wl,
        background_correction=background_correction,
        detector_name=detector_name,
    )

    wl_arr = np.asarray(wl, dtype=np.float64)
    axis_id = compute_axis_id(wl_arr)
    axis_min = float(np.min(wl_arr))
    axis_max = float(np.max(wl_arr))
    axis_points = int(wl_arr.size)
    axis_res = float((axis_max - axis_min) / axis_points) if axis_points > 1 and axis_max > axis_min else None

    frame_width = int(raw_meta.get("Frame Width", axis_points))
    frame_height = int(raw_meta.get("Frame Height", 1))
    num_frames = int(raw_meta.get("Number of Frames", 1))

    if data_classification is None:
        if frame_height > 1:
            data_classification = "spectral_image_repetitions" if num_frames > 1 else "spectral_image"
        elif num_frames > 1:
            data_classification = "repetitions"
        else:
            data_classification = "single"

    acq_time = _parse_optional_datetime(raw_meta.get("Extended ISO Date and Time"))

    return CanonicalMetadata(
        spectrum_id=compute_spectrum_id(checksum, rep_idx),
        group_id=grp_id,
        sample_name=sample_name,
        replicate_index=rep_idx,
        sample_type=s_type,
        instrument_type="spe_princeton",
        instrument_params=optical_params,
        axis_id=axis_id,
        axis_type="wavelength",
        axis_unit="nm",
        intensity_unit="counts",
        axis_min=axis_min,
        axis_max=axis_max,
        axis_points=axis_points,
        axis_resolution=axis_res,
        frame_width=frame_width,
        frame_height=frame_height,
        num_frames=num_frames,
        data_classification=data_classification,
        source_file=path.name,
        acquisition_time=acq_time,
        checksum=checksum,
        blank_ref=blank_ref,
        extra={
            "spe_version": spe_version,
            "numpy_dtype": np.dtype(raw_meta["Numpy Type"]).name if "Numpy Type" in raw_meta else None,
            "item_size_bytes": int(raw_meta["Item Size"]) if "Item Size" in raw_meta else None,
        },
    )


def build_canonical_list_from_xlsx(
    filepath: Union[str, Path],
    wl: np.ndarray,
    intensities: np.ndarray,
    raw_meta: Dict[str, Any],
    *,
    group_id: Optional[str] = None,
    sample_type: Optional[SampleType] = None,
    blank_ref: Optional[str] = None,
) -> list[CanonicalMetadata]:
    """
    Construye y valida la lista de `CanonicalMetadata` v0.1 para cada espectro/réplica
    contenido en un archivo `.XLSX` de espectrómetro compacto AvaSpec.
    """
    path = Path(filepath)
    checksum = compute_checksum(path)
    sample_name = extract_sample_base_name(path)
    grp_id = group_id if group_id is not None else sample_name
    s_type = sample_type if sample_type is not None else infer_sample_type(sample_name)

    wl_arr = np.asarray(wl, dtype=np.float64)
    axis_id = compute_axis_id(wl_arr)
    axis_min = float(np.min(wl_arr))
    axis_max = float(np.max(wl_arr))
    axis_points = int(wl_arr.size)
    axis_res = float((axis_max - axis_min) / axis_points) if axis_points > 1 and axis_max > axis_min else None
    central_wl = round((axis_min + axis_max) / 2.0, 6) if axis_max > 0 else None

    n_spectra = int(intensities.shape[1]) if intensities.ndim > 1 else 1
    classification: DataClassification = "repetitions" if n_spectra > 1 else "single"

    # Tiempo de integración en ms -> convertir a segundos (SI)
    raw_time_ms = raw_meta.get("Time [msec]") or raw_meta.get("Integration Time [msec]")
    raw_averages = raw_meta.get("Number of Averages")
    raw_dates = raw_meta.get("Date/Time")
    raw_timestamps = raw_meta.get("Timestamp")
    instrument_serial = raw_meta.get("Instrument")

    records: list[CanonicalMetadata] = []
    for idx in range(n_spectra):
        t_ms = raw_time_ms[idx] if isinstance(raw_time_ms, list) else raw_time_ms
        integration_time_s = float(t_ms) / 1000.0 if t_ms is not None and float(t_ms) > 0 else None

        avg_val = raw_averages[idx] if isinstance(raw_averages, list) else raw_averages
        accumulations = int(avg_val) if avg_val is not None and int(avg_val) > 0 else None

        dt_val = raw_dates[idx] if isinstance(raw_dates, list) else raw_dates
        acq_time = _parse_optional_datetime(dt_val)

        hw_ts = raw_timestamps[idx] if isinstance(raw_timestamps, list) else raw_timestamps

        optical_params = OpticalParams(
            instrument_type="avaspec_xlsx",
            integration_time_s=integration_time_s,
            accumulations=accumulations,
            grating_l_mm=None,
            central_wavelength_nm=central_wl,
            analog_gain=None,
            em_gain=None,
            detector_temp_c=None,
            slit_width_um=None,
            laser_wavelength_nm=None,
            background_correction=None,
            detector_name=str(instrument_serial).strip() if instrument_serial else None,
        )

        records.append(
            CanonicalMetadata(
                spectrum_id=compute_spectrum_id(checksum, idx),
                group_id=grp_id,
                sample_name=sample_name,
                replicate_index=idx,
                sample_type=s_type,
                instrument_type="avaspec_xlsx",
                instrument_params=optical_params,
                axis_id=axis_id,
                axis_type="wavelength",
                axis_unit="nm",
                intensity_unit="counts",
                axis_min=axis_min,
                axis_max=axis_max,
                axis_points=axis_points,
                axis_resolution=axis_res,
                frame_width=axis_points,
                frame_height=1,
                num_frames=1,
                data_classification=classification,
                source_file=path.name,
                acquisition_time=acq_time,
                checksum=checksum,
                blank_ref=blank_ref,
                extra={
                    "hardware_timestamp": hw_ts,
                    "total_replicates_in_file": n_spectra,
                },
            )
        )

    return records

