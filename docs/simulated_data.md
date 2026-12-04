# Datos ópticos simulados

Esta copia se distribuye con perfiles de intensidad sintéticos. No contiene
intensidades experimentales en los 12 archivos ópticos de referencia.

## Alcance

Los archivos sustituidos son:

- `dataFiles/Gain5.SPE`
- `dataFiles/Testfile_Single_SPE3.spe`
- `dataFiles/W_lamp_0.SPE` a `dataFiles/W_lamp_7.SPE`
- `dataFiles/imagen_espectral_310.SPE`
- `dataFiles/blanco.xlsx`

El resto de los archivos versionados se conserva como código, documentación,
configuración o material auxiliar.

## Propiedades conservadas

- Nombre y extensión de cada archivo.
- Ejes de longitud de onda y calibración.
- Dimensiones 1D, 2D y 3D.
- Tipo de datos.
- Cabeceras, fechas y metadatos instrumentales.
- Compatibilidad con los parsers existentes.

Solo se modifica el bloque numérico de intensidades. En `blanco.xlsx` se
modifican las celdas de intensidad desde la fila 6 y desde la columna B.

## Método reproducible

Cada perfil combina una línea base, una deriva, entre 6 y 12 picos gaussianos
estrechos o anchos y ruido. Los perfiles de un archivo comparten la estructura
básica, pero sus amplitudes, posiciones y anchos varían de forma independiente.
La escala se limita al rango global del archivo original correspondiente.

La semilla fija es `20261204`. Los parámetros, formas y semillas por archivo
quedan registrados en `dataFiles/SIMULATED_DATA.json`.

Para regenerar los datos desde los originales:

```powershell
python tools/generate_simulated_optical_data.py
```

El generador no cambia el eje de longitud de onda ni los metadatos.
