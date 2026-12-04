# main.py
Archivo central desde el que ejecutar

# parsers/
- __init__.py
- spe_parser.py         
- xlsx_parser.py        

# utils/
- __init__.py
- file_classifier.py    # Clasificación 
    - Capa 1: Extensión del archivo 
    - Capa 2: Raiz del nombre del archivo
- file_sorter.py # Es para cambiar el orden de los espectros de una manera específica (poco desarrollado, solo si interesa, para reordenar)
- metadata_utils.py # Asigna un metadata común a los datos que son iguales y avisa de cambios
- plot.py # Gráficos de líneas y de calor (si hay varias reps en mapas de calor se puede pasar de unas a otras con las flechas del ordenador)

# models/
- __init__.py
- spectral_data.py

