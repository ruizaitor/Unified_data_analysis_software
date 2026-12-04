"""Generate reproducible synthetic intensity profiles in optical fixture files."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import openpyxl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from speFormatter import spe as spe_parser  # noqa: E402
from speFormatter.helperFiles import speHelper  # noqa: E402


OPTICAL_FILES = (
    "Gain5.SPE",
    "Testfile_Single_SPE3.spe",
    "W_lamp_0.SPE",
    "W_lamp_1.SPE",
    "W_lamp_2.SPE",
    "W_lamp_3.SPE",
    "W_lamp_4.SPE",
    "W_lamp_5.SPE",
    "W_lamp_6.SPE",
    "W_lamp_7.SPE",
    "blanco.xlsx",
    "imagen_espectral_310.SPE",
)
SEED = 20261204


def _file_seed(path: Path) -> int:
    digest = hashlib.sha256(path.name.encode("utf-8")).digest()
    return SEED + int.from_bytes(digest[:8], "little")


def _intensity_limits(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("Cannot simulate an array without finite intensity values")
    low = float(finite.min())
    high = float(finite.max())
    if low == high:
        high = low + 1.0
    return low, high


def _profile(
    rng: np.random.Generator,
    width: int,
    centers: np.ndarray,
    low: float,
    high: float,
) -> np.ndarray:
    x = np.linspace(0.0, 1.0, width, endpoint=False)
    signal = np.full(width, 0.08 + rng.uniform(-0.01, 0.01))

    slope = rng.uniform(-0.04, 0.04)
    signal += slope * (x - 0.5)
    signal += 0.012 * np.sin(2.0 * np.pi * rng.uniform(0.7, 1.5) * x + rng.uniform(0.0, 2 * np.pi))

    for center in centers:
        shifted_center = np.clip(center + rng.normal(0.0, 0.0035), 0.0, 1.0)
        width_sigma = rng.lognormal(mean=np.log(0.012), sigma=0.55)
        amplitude = rng.uniform(0.25, 0.95)
        signal += amplitude * np.exp(-0.5 * ((x - shifted_center) / width_sigma) ** 2)

    signal += rng.normal(0.0, 0.012, width)
    signal -= signal.min()
    peak = signal.max()
    if peak > 0:
        signal /= peak
    return low + signal * (high - low)


def _profiles(shape: tuple[int, ...], seed: int, low: float, high: float) -> np.ndarray:
    width = shape[-1]
    profile_count = int(np.prod(shape[:-1])) if shape[:-1] else 1
    rng = np.random.default_rng(seed)
    centers = np.sort(rng.uniform(0.04, 0.96, rng.integers(6, 13)))
    generated = np.stack(
        [_profile(rng, width, centers, low, high) for _ in range(profile_count)]
    )
    return generated.reshape(shape)


def simulate_spe(path: Path) -> dict[str, object]:
    raw = path.read_bytes()
    parsed = spe_parser.get_spectra(str(path))
    spectra = np.asarray(parsed["Spectra"])
    metadata = parsed["Metadata"]
    shape = tuple(int(value) for value in spectra.shape)
    dtype = spectra.dtype
    low, high = _intensity_limits(spectra)
    generated = _profiles(shape, _file_seed(path), low, high)

    info = np.iinfo(dtype) if np.issubdtype(dtype, np.integer) else None
    if info is not None:
        generated = np.clip(np.rint(generated), info.min, info.max).astype(dtype)
    else:
        generated = generated.astype(dtype)

    expected = generated.nbytes
    start = int(speHelper.SPE_data_frmt_and_loc["Spectra"])
    end = start + expected
    if end > len(raw):
        raise ValueError(f"{path.name}: simulated payload exceeds file size")
    if int(metadata["SPE Version"] * 10) >= 30:
        xml_offset = struct.unpack_from("<Q", raw, 678)[0]
        if end > xml_offset:
            raise ValueError(f"{path.name}: simulated payload overlaps XML metadata")

    simulated = bytearray(raw)
    simulated[start:end] = generated.tobytes()
    path.write_bytes(simulated)

    return {
        "file": path.name,
        "format": "SPE",
        "shape": shape,
        "dtype": str(dtype),
        "intensity_range": [low, high],
        "wavelength_points": int(metadata["Frame Width"]),
        "seed": _file_seed(path),
    }


def simulate_xlsx(path: Path) -> dict[str, object]:
    workbook = openpyxl.load_workbook(path)
    sheet = workbook.active
    values = np.asarray(
        [
            [
                float(sheet.cell(row=row, column=column).value)
                for column in range(2, sheet.max_column + 1)
            ]
            for row in range(6, sheet.max_row + 1)
        ],
        dtype=float,
    )
    low, high = _intensity_limits(values)
    generated = _profiles(
        (sheet.max_column - 1, sheet.max_row - 5),
        _file_seed(path),
        low,
        high,
    )
    row_count = sheet.max_row - 5
    column_count = sheet.max_column - 1
    workbook.close()

    with zipfile.ZipFile(path, "r") as archive:
        entries = {info.filename: (info, archive.read(info)) for info in archive.infolist()}

    worksheet_names = [
        name
        for name in entries
        if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
        and b'<c r="B6"' in entries[name][1]
    ]
    if len(worksheet_names) != 1:
        raise ValueError(f"{path.name}: expected one compatible worksheet")

    worksheet_name = worksheet_names[0]
    info, payload = entries[worksheet_name]
    worksheet_xml = payload.decode("utf-8")
    replacements: dict[str, float] = {}
    for spectrum_index in range(column_count):
        column_letter = openpyxl.utils.get_column_letter(spectrum_index + 2)
        for point_index in range(row_count):
            reference = f"{column_letter}{point_index + 6}"
            replacements[reference] = float(generated[spectrum_index, point_index])

    cell_pattern = re.compile(
        r'<c\b(?=[^>]*\br="([A-Z]+\d+)")[^>]*>.*?</c>',
        flags=re.DOTALL,
    )
    replaced_references: set[str] = set()

    def replace_cell(match: re.Match[str]) -> str:
        reference = match.group(1)
        value = replacements.get(reference)
        if value is None:
            return match.group(0)
        replacement, count = re.subn(
            r"<v>[^<]*</v>",
            f"<v>{value:.17g}</v>",
            match.group(0),
            count=1,
        )
        if count != 1:
            raise ValueError(f"{path.name}: cell {reference} has no numeric value")
        replaced_references.add(reference)
        return replacement

    worksheet_xml = cell_pattern.sub(replace_cell, worksheet_xml)
    missing = replacements.keys() - replaced_references
    if missing:
        raise ValueError(f"{path.name}: missing numeric cells, e.g. {next(iter(missing))}")
    entries[worksheet_name] = (info, worksheet_xml.encode("utf-8"))

    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=path.suffix,
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        with zipfile.ZipFile(temporary_path, "w") as archive:
            for entry_info, entry_payload in entries.values():
                archive.writestr(entry_info, entry_payload)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "file": path.name,
        "format": "XLSX",
        "shape": [row_count, column_count],
        "dtype": "float64",
        "intensity_range": [low, high],
        "wavelength_points": row_count,
        "seed": _file_seed(path),
    }


def generate(data_dir: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for name in OPTICAL_FILES:
        path = data_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append(simulate_spe(path) if path.suffix.lower() == ".spe" else simulate_xlsx(path))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "dataFiles",
        help="Directory containing the 12 versioned optical reference files.",
    )
    args = parser.parse_args()
    records = generate(args.data_dir.resolve())
    manifest = {
        "description": "Reproducible synthetic intensity profiles; wavelength axes and file metadata are preserved.",
        "seed": SEED,
        "files": records,
    }
    manifest_path = args.data_dir / "SIMULATED_DATA.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Simulated {len(records)} files; manifest: {manifest_path}")


if __name__ == "__main__":
    main()
