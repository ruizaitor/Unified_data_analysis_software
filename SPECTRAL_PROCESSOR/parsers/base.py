from abc import ABC, abstractmethod
from typing import Union, BinaryIO, List, Dict, Any
from pathlib import Path

try:
    from models.spectral_data import SpectralData
except (ImportError, ValueError):
    from SPECTRAL_PROCESSOR.models.spectral_data import SpectralData

SourceType = Union[str, Path, BinaryIO]


class BaseSpectrumParser(ABC):
    """
    Contrato abstracto para todos los parsers de formatos espectroscópicos.
    Garantiza la compartimentación del código: cualquier nuevo instrumento o formato
    debe implementar esta interfaz sin modificar el motor de ingesta ni la capa de análisis.
    Soporta rutas locales y buffers en memoria (útil para cloud storage S3/GCS y streams).
    """

    @property
    def supported_extensions(self) -> List[str]:
        """
        Lista de extensiones soportadas normalizadas en mayúsculas (ej: ['.SPE', '.SPE3']).
        """
        return getattr(self, "_supported_extensions", [])

    @abstractmethod
    def parse_single(self, source: SourceType) -> Dict[str, Any]:
        """
        Parsea un único archivo o stream espectral.

        Returns:
            dict con las claves mínimas:
                - 'wl': array 1D con las longitudes de onda o eje X.
                - 'I': array numérico con las intensidades (1D, 2D o 3D).
                - 'metadata': dict con metadatos asociados a la medición.
        """
        pass

    @abstractmethod
    def parse_group(self, sources: List[SourceType], **kwargs) -> SpectralData:
        """
        Parsea y consolida un grupo de adquisiciones/réplicas correspondientes
        a la misma muestra o condición experimental.

        Returns:
            Instancia de SpectralData con arrays combinados y metadatos consolidados.
        """
        pass

