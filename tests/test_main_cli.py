import shutil
from pathlib import Path

import main
from spectral.catalog import SpectralCatalogIndexer


def test_cli_indexes_and_reindexes_without_web(tmp_path: Path, capsys) -> None:
    source = tmp_path / "input"
    source.mkdir()
    shutil.copyfile(
        Path(__file__).resolve().parent.parent / "dataFiles" / "Gain5.SPE",
        source / "Gain5.SPE",
    )
    storage = tmp_path / "store"
    args = ["--data-dir", str(source), "--storage-dir", str(storage), "--no-plot"]
    main.main(args)
    output = capsys.readouterr().out
    assert "Total espectros: 1 (1 grupos)" in output
    assert "RESUMEN DE DATOS PROCESADOS" in output
    assert len(SpectralCatalogIndexer(storage).repository.list_all_metadata()) == 1

    main.main([*args, "--reindex"])
    assert "Total espectros: 1 (1 grupos)" in capsys.readouterr().out
    assert len(SpectralCatalogIndexer(storage).repository.list_all_metadata()) == 1

    (storage / "catalog.duckdb").unlink()
    main.main(args)
    assert "Total espectros: 1 (1 grupos)" in capsys.readouterr().out
    assert (storage / "catalog.duckdb").is_file()
