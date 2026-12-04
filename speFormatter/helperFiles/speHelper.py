import struct
import dateutil.parser as parser
import numpy as np
import re

def from_bytes(b, format, offset):
    '''
    Extracts information of type 'format' in bytes 'b' in position 'offset'

    Copied from github.com/HydraSpex/SPE_Handler
    '''
    calcsize = struct.calcsize(format)
    return struct.unpack(format, b[offset:offset+calcsize])[0]

def get_numpy_type_spe_data(bytes, get_itemsize=False):
    '''
    Es cómo se almacenan los valores numéricos de los espectros en el archivo
    '''
    to_np_type = [np.float32,   # código 0 → decimal 32 bits  (4 bytes)
    np.int32,      # código 1 → entero con signo 32 bits (4 bytes)
    np.int16,      # código 2 → entero con signo 16 bits (2 bytes)
    np.uint16,     # código 3 → entero sin signo 16 bits (2 bytes)  ← tu caso
    np.float64,    # código 4 → decimal 64 bits  (8 bytes)
    np.uint8,      # código 5 → entero sin signo 8 bits  (1 byte)
    None,          # código 6 → no soportado
    np.uint32,     # código 7 → entero sin signo 32 bits (4 bytes)
    ]

    np_type = to_np_type[from_bytes(bytes, *SPE_data_frmt_and_loc["Spectra Data Type"])]

    if np_type is None:
        raise ValueError(f"Unsupported SPE data type code: {data_type}")

    if get_itemsize: # Es cuántos bytes ocupa UN solo valor del espectro
        itemsize = np.dtype(np_type).itemsize
        return np_type, itemsize
    else:
        return np_type

def decode_and_format_time(time_bytes):
    '''
    Decode time as 10 bytes into utf-8 and format the result
    '''
    time = time_bytes.decode("utf-8", "ignore")
    return time[:2] + ":" + time[2:4] + ":" + time[4:]

def decode_and_format_date_and_time(date_bytes, local_time_bytes, UTC_time_bytes):
    '''
    Decode time and date and format them in ISO 8601
    '''
    date = date_bytes.decode("utf-8", "ignore")[:9]
    local_time = local_time_bytes.decode("utf-8", "ignore")
    UTC_time = UTC_time_bytes.decode("utf-8", "ignore")
    UTC_time = UTC_time[:2] + ":" + UTC_time[2:4] + ":" + UTC_time[4:]

    time_delta = int(local_time[:2]) - int(UTC_time[:2])
    # print(time_delta)
    if time_delta < -12:
        date[2:] = str(int(date[2:]) - 1)
        time_delta += 24
        date_and_time = date + " " + UTC_time + " +" + str(time_delta)
    elif time_delta > 12:
        date[2:] = str(int(date[2:]) + 1)
        time_delta += -24
        date_and_time = date + " " + UTC_time + " -" + str(time_delta)
    elif time_delta > 0:
        date_and_time = date + " " + UTC_time + " +" + str(time_delta)
    else:
        date_and_time = date + " " + UTC_time + " " + str(time_delta)

    # print(date_and_time)

    date_obj = parser.parse(date_and_time)
    return date_obj.isoformat()

# Dictionary with type of data and positon of bits in SPE files (mainly SPE2.X)
SPE_data_frmt_and_loc = {
    "SPE Version": ("f", 1992),
    "Spectra Data Type": ("h", 108),
    "Frame Width": ("H", 42),
    "Frame Height": ("H", 656),
    "Number of Frames": ("i", 1446),
    "Laser Wavelength": ("d", 3311),
    "Exposure Time": ("f", 10),
    "Central Wavelength": ("f", 72),
    "Grating": ("32f", 650),
    "Background Correction": ("i", 150),
    "Initial Spectral Wavelength": ("d", 3183),
    "Final Spectral Wavelength": ("d", 3199),
    "Raw Date": ("16s", 20),
    "Raw Local Time": ("6s", 172),
    "Raw UTC Time": ("6s", 179),
    "Spectra": 4100,
    "Accumulations": ("i", 668),
    "Wavelength units": ("16s", 3018),
    "Gain": ("h", 148),
    "CCD": ("h", 40),
    "XML Metadata": ("Q", 678)
}

# METADATA SPE 2
def extract_units_from_label(label_bytes):
    """
    Extrae nombre y unidades de un label.
    Ejemplo: b'Wavelength [nm]\x00\x00...' → ('Wavelength', 'nm')
    """
    if isinstance(label_bytes, bytes):
        label = label_bytes.decode('utf-8', 'ignore').strip('\x00').strip()
    else:
        label = label_bytes

    match = re.search(r'(\w+)\s\[(\w+)\]$', label)
    if match:
        return match.group(1), match.group(2)
    return label, None

def find_string_in_header(bytes_data, search_text, header_size=4100):
    """
    Busca un string en todo el header SPE byte a byte.
    
    Parameters:
        bytes_data: bytes del archivo SPE
        search_text: string a buscar (ej: "Pixel")
        header_size: tamaño del header (4100 para SPE 2.x)
    
    Returns:
        list de tuplas (offset, contexto) donde se encontró
    """
    header = bytes_data[:header_size]
    search_bytes = search_text.encode('utf-8')
    results = []
    
    offset = 0
    while offset < len(header):
        pos = header.find(search_bytes, offset)
        if pos == -1:
            break
        
        # Leer contexto alrededor (20 bytes después del inicio)
        context_raw = header[pos:pos + 40]
        context = context_raw.decode('utf-8', 'ignore').strip('\x00').strip()
        
        results.append((pos, context))
        offset = pos + 1
    
    # Imprimir resultados
    if results:
        print(f"\n'{search_text}' encontrado {len(results)} vez(es):")
        for pos, context in results:
            print(f"  Offset {pos:4d} | Contexto: '{context}'")
    else:
        print(f"\n'{search_text}' NO encontrado en el header")
    
    return results


# METADATA SPE3
LIGHTFIELD_UNITS = {
    # Wavelength / Light
    "Nanometers": "nm",
    "Micrometers": "µm",
    "WaveNumbers": "cm⁻¹",
    "ElectronVolts": "eV",
    # Time
    "Milliseconds": "ms",
    "Microseconds": "µs",
    "Seconds": "s",
    "Minutes": "min",
}

def get_unit_abbreviation(lightfield_name, default="?"):
    '''
    Convierte nombre de unidad LightField a abreviación.
    Ejemplo: "Nanometers" → "nm"
    '''
    return LIGHTFIELD_UNITS.get(lightfield_name, default)

def find_string_in_xml(root, search_text):
    """
    Busca un string en todo el XML del SPE.
    
    Parameters:
        root: ElementTree root del XML
        search_text: string a buscar (ej: "laser")
    
    Returns:
        list de elementos donde se encontró
    """
    results = []
    for elem in root.iter():
        if search_text.lower() in elem.tag.lower() or (elem.text and search_text.lower() in elem.text.lower()):
            results.append(elem)
    
    # Imprimir resultados
    if results:
        print(f"\n'{search_text}' encontrado {len(results)} vez(es) en el XML:")
        for elem in results:
            print(f"  Tag: '{elem.tag}' | Text: '{elem.text.strip() if elem.text else ''}'")
    else:
        print(f"\n'{search_text}' NO encontrado en el XML")
    
    return results
