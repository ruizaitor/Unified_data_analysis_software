import numpy as np
import pandas as pd
import codecs #decoders to read files easily. function codecs.open() could be replaced with open() and a bit of modification
import ast #to transform strings to dict


def spectralFormatter(file):
    '''
    Function that takes a spectrum file and turns it into a pandas DataFrame
    and a dictionary with metadadata

    Parameters:
        file: string
            Direcion of the file to be formatted
    Returns:
        data: DataFrame
            Spectrum data in DataFrame format
        metadata: dict
            Dictionary with all the metadata of the spectrum
    '''
    if file[-4:] == ".spe":
        return
    else:
        return

def load_raw(path):
    """
    Load the a *.raw file. Due to needed information from "run.info" file a path must be specified instead of the proper file.
    
    This function only load 1 .raw intead of a folder.

    Parameters
    ----------
    path : TYPE
        DESCRIPTION.

    Returns
    -------
    df : TYPE pd.DataFrame
        DESCRIPTION. Dataframe with the mass spectra from a mesurement. 1st collumn is the mass, the rest are the mass spectra measured
    dictionary_list : TYPE dict
        DESCRIPTION. Metadata of the experiment

    """
    with codecs.open(path + "/" + "1.raw", "r", "ASCII") as file:
        raw_data = file.read()
    raw_data_split = raw_data.split('\n')
    
    with codecs.open(path + "/" + "run.info", "r", "ASCII") as file:
        info = file.read()
    info_dict = ast.literal_eval(info)
    
    try:
        dwell_time = info_dict['SegmentInfo'][0]["NumAccumulations1"]*info_dict['SegmentInfo'][0]["NumAccumulations2"]*info_dict['SegmentInfo'][0]["SegmentInfo"]["AcquisitionPeriodNs"]
    except:
        dwell_time = info_dict["NumAccumulations1"]*info_dict["NumAccumulations2"]*info_dict['SegmentInfo'][0]["AcquisitionPeriodNs"]
    dictionary_list = []
    length_list = []
    cumsum_list = []
    measurement_time_list = []
    for element in raw_data_split[:-1]: #last element is empty
        aux_dict = ast.literal_eval(element) #convert the string into a dict
        dictionary_list.append(aux_dict)
        # length_list.append(len(aux_dict["raw"]))
        cumsum_list.append(np.cumsum(aux_dict["raw"])) #adc to cps by cusum
        measurement_time_list.append(dwell_time*aux_dict["acq"])
        
    info_dict["Measurent Time"] = measurement_time_list
        
    initial_time = info_dict['SegmentInfo'][0]['AcquisitionTriggerDelayNs']
   
    
    c1,c2 = info_dict["MassCalCoefficients"] #coeficients to 
    time= (initial_time+0.5*np.linspace(0, len(aux_dict["raw"])-1, len(aux_dict["raw"]))) #time in ns
    mass = (time* c2 + c1 )**2 #convert time to mas
    
    array = np.transpose(np.array(cumsum_list))
    df = pd.DataFrame(mass, columns = ["Mass"])
    df = pd.concat([df, pd.DataFrame(array)], axis = 1)

    return df, info_dict
