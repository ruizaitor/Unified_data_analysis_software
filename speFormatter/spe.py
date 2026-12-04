import re
import numpy as np
import xml.etree.ElementTree as ET
import speFormatter.helperFiles.speHelper as hlp

def get_SPE2_metadata(bytes_data):
    '''
    Function to obtain dictionary with metadata from SPE2.X file

    Adapted from github.com/HydraSpex/SPE_Handler

    Parameters:
        bytes_data: bytes object
            Bytes of .spe file obtained from opened file in binary mode

    Returns:
        out: dictionary
            Dictionary with extracted metadata
    '''
                          
    get_data = lambda data_name: hlp.from_bytes(
        bytes_data, *hlp.SPE_data_frmt_and_loc[data_name]
    )
    
    #hlp.find_string_in_header(bytes_data, "Wavelength") # Para buscar strings en el header y ver dónde están (debug)

    # FILE INFO
    SPE_version = round(get_data("SPE Version"), 1)
    np_type, itemsize = hlp.get_numpy_type_spe_data(bytes_data, get_itemsize=True)

    # FRAMES
    frame_width = get_data("Frame Width")
    frame_height = get_data("Frame Height")
    num_frames = get_data("Number of Frames")

    # EXPERIMENTAL CONDITIONS
    exp_time = get_data("Exposure Time")
    grating = get_data("Grating")
    background = bool(get_data("Background Correction"))
    accumulations = get_data("Accumulations")
    gain = get_data("Gain")
    ccd = get_data("CCD")

    # WAVELENGTHS
    laser_wl = get_data("Laser Wavelength")
    central_wl = get_data("Central Wavelength")
    initial_wl = get_data("Initial Spectral Wavelength")
    final_wl = get_data("Final Spectral Wavelength")
    range_wl = [initial_wl, final_wl]
    wavelengths = np.linspace(initial_wl, final_wl, frame_width)
    resolution = (final_wl - initial_wl) / frame_width

    # UNITS
    wl_units = hlp.extract_units_from_label(get_data("Wavelength units"))
    wl_unit = wl_units[1]
    # DATE AND TIME
    extended_ISO_date_and_time = hlp.decode_and_format_date_and_time(
        get_data("Raw Date"),
        get_data("Raw Local Time"),
        get_data("Raw UTC Time")
    )


    return {
        "SPE Version": SPE_version,
        "CCD": ccd,
        "Numpy Type": np_type,
        "Item Size": itemsize,
        "Frame Width": frame_width,
        "Frame Height": frame_height,
        "Number of Frames": num_frames,
        "Gain": gain,
        "Grating [l/mm]": grating,
        "Background Correction": background,
        "Accumulations": accumulations,
        "Exposition Time [s]": exp_time,
        "Extended ISO Date and Time": extended_ISO_date_and_time,
        f"Range Wavelengths [{wl_unit}]": range_wl,
        f"Laser Wavelength [{wl_unit}]": laser_wl,
        f"Central Wavelength [{wl_unit}]": central_wl,
        "Wavelengths": wavelengths,
        f"Resolution [{wl_unit}/pixel]": resolution,
    }

def get_SPE3_metadata(bytes_data):
    '''
    Function to obtain dictionary with metadata from SPE3.X file
    by parsing the XML footer block.

    Parameters:
        bytes_data: bytes object
            Bytes of .spe file obtained from opened file in binary mode

    Returns:
        out: dictionary
            Dictionary with extracted metadata
    '''
    get_data = lambda data_name: hlp.from_bytes(
        bytes_data, *hlp.SPE_data_frmt_and_loc[data_name]
    )
    # DEBUG temporal - buscar string en todo el XML
    '''
    unit_keywords=['kilo', 'nanometer', 'meter', 'second', 'milli']
    for i in unit_keywords:
        hlp.find_string_in_xml(root, i)'''


    # ── EXTRAER XML ─────────────────────────────────────
    xml_offset = int(get_data("XML Metadata"))
    xml_string = bytes_data[xml_offset:].decode('utf-8', errors='ignore').strip('\x00')
    root = ET.fromstring(xml_string)

    # IDENTIFICADORES QUE SE REPITEN EN EL XML (TAGS)
    ns = {
        'spe': 'http://www.princetoninstruments.com/spe/2009',
        'exp': 'http://www.princetoninstruments.com/experiment/2009'
    }

    # ── FILE INFO ───────────────────────────────────────
    SPE_version = float(root.attrib['version'])
    np_type, itemsize = hlp.get_numpy_type_spe_data(bytes_data, get_itemsize=True)

    # ── FRAMES ──────────────────────────────────────────
    outer_block = root.find('.//spe:DataFormat/spe:DataBlock', ns)
    inner_block = outer_block.find('spe:DataBlock', ns)

    num_frames = int(outer_block.attrib['count'])
    frame_width = int(inner_block.attrib['width'])
    frame_height = int(inner_block.attrib['height'])

    # ── WAVELENGTHS ─────────────────────────────────────
    wl_mapping = root.find('.//spe:Calibrations/spe:WavelengthMapping', ns)
    laser_wl = float(root.find('.//exp:WavelengthLaserLine', ns).text)
    wavelengths = np.fromstring(wl_mapping.find('spe:Wavelength', ns).text, sep=',')
    initial_wl = wavelengths[0]
    final_wl = wavelengths[-1]
    range_wl = [initial_wl, final_wl]
    resolution = (final_wl - initial_wl) / len(wavelengths)

    # ── EXPERIMENTAL CONDITIONS ─────────────────────────
    camera = root.find('.//exp:Devices/exp:Cameras/exp:Camera', ns)
    spectrometer = root.find('.//exp:Devices/exp:Spectrometers/exp:Spectrometer', ns)

    # Exposure time (XML almacena en ms → convertir a s)
    exp_time = float(camera.find('.//exp:ShutterTiming/exp:ExposureTime', ns).text)


    # Grating: "[500nm,150][2][0]" → 150
    grating_selected = spectrometer.find('exp:Grating/exp:Selected', ns).text
    grating_match = re.search(r',(\d+)\]', grating_selected)
    grating = int(grating_match.group(1)) if grating_match else grating_selected

    # Central wavelength
    central_wl = float(spectrometer.find('exp:Grating/exp:CenterWavelength', ns).text)

    # Gain
    adc = camera.find('.//exp:Adc', ns)
    analog_gain = adc.find('exp:AnalogGain', ns).text
    em_gain = int(adc.find('exp:EMGain', ns).text)

    # Background correction
    bg_enabled = camera.find(
        './/exp:OnlineCorrections/exp:BackgroundCorrection/exp:Enabled', ns
    ).text
    background = bg_enabled.strip().lower() == 'true' # Como está en XML es un string, hay que convertirlo a booleano comparando con 'true'

    # Accumulations
    frames_combined = camera.find(
        './/exp:OnlineProcessing/exp:FrameCombination/exp:FramesCombined', ns
    )
    accumulations = int(frames_combined.text) if frames_combined is not None else 1

    # Sensor
    sensor_name = camera.find('.//exp:Sensor/exp:Information/exp:SensorName', ns).text

    # ── DATE AND TIME ───────────────────────────────────
    origin = root.find('.//spe:DataHistories/spe:DataHistory/spe:Origin', ns)
    extended_ISO_date_and_time = origin.attrib['created']

        # ── UNITS ───────────────────────────────────────────
    wl_unit_text = root.find('.//exp:Wavelength[@type="LightUnit"]', ns)
    wl_unit = hlp.get_unit_abbreviation(wl_unit_text.text) if wl_unit_text is not None else 'error'

    time_unit_text = root.find('.//exp:ExposureStartedTimeStamp', ns)
    time_unit = hlp.get_unit_abbreviation(time_unit_text.text) if time_unit_text is not None else 'error'


    # ── RETORNO ─────────────────────────────────────────
    return {
        "SPE Version": SPE_version,
        "CCD": sensor_name,
        "Numpy Type": np_type,
        "Item Size": itemsize,
        "Frame Width": frame_width,
        "Frame Height": frame_height,
        "Number of Frames": num_frames,
        "Gain": f"{analog_gain} (EM: {em_gain})",
        "Grating [l/mm]": grating,
        "Background Correction": background,
        "Accumulations": accumulations,
        f"Exposition Time [{time_unit}]": exp_time,
        "Extended ISO Date and Time": extended_ISO_date_and_time,
        f"Range Wavelengths [{wl_unit}]": range_wl,
        f"Laser Wavelength [{wl_unit}]": laser_wl,
        f"Central Wavelength [{wl_unit}]": central_wl,
        "Wavelengths": wavelengths,
        f"Resolution [{wl_unit}/pixel]": resolution,
    }

def get_data_array(bytes_data, frames, width, height=1):
    '''
    Get array of spectral data from .spe file.

    Parameters:
        bytes_data: bytes_data object
        frames: int - Number of measurements realized
        width: int - Width of the sensor in pixels
        height: int - Height of the sensor in pixels (1 for spectra)

    Returns:
        out: ndarray with shape (frames, height, width)
    '''
    np_type = hlp.get_numpy_type_spe_data(bytes_data)
    data = np.frombuffer(bytes_data,
                         dtype=np_type,
                         count=frames*height*width,
                         offset=hlp.SPE_data_frmt_and_loc["Spectra"])
    return np.reshape(data, (frames, height, width))

def get_spectra(filename):
    '''
    Main function: reads a .spe file and returns metadata + spectral data.

    Parameters:
        filename: str - Path to .spe file

    Returns:
        dict with keys "Metadata" and "Spectra"
    '''
    spe_file = open(filename, "rb")
    bytes = spe_file.read()

    get_data = lambda data_name: hlp.from_bytes(
        bytes, *hlp.SPE_data_frmt_and_loc[data_name]
    )

    SPE_version = round(get_data("SPE Version"), 1)

    if SPE_version < 3.0:
        metadata = get_SPE2_metadata(bytes)
    elif SPE_version >= 3.0:
        metadata = get_SPE3_metadata(bytes)


    data = get_data_array(
        bytes,
        metadata["Number of Frames"],
        metadata["Frame Width"],
        metadata["Frame Height"]
    )

    return {"Metadata": metadata, "Spectra": data}
