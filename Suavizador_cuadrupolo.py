# -*- coding: utf-8 -*-
"""
Data treatment for quadrupole measurements with the smoother

Created on Mon Sep 15 16:05:03 2025

@author: Cristian Soto
"""


import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import scipy

import matplotlib 
import math
import os 

matplotlib.rc('xtick', labelsize = 18) 
matplotlib.rc('ytick', labelsize = 18)
matplotlib.rc('font', size = 20)
matplotlib.rc('figure', figsize = (11, 7))

def load_files(path, skip_rows = 0, skip_footer = 0, metadata_rows = 0, sort = True):
    """
    Load csv files into a list of pd.Dataframes
    
    Parameters
    ----------
    path : TYPE string
        DESCRIPTION. Path to load archives
    skip_rows : TYPE,Int optional
        DESCRIPTION. The default is 0. Rows to skip reading the file
    skip_footer : TYPE,Int optional
        DESCRIPTION. The default is 0. Rows in the end of the file to skip
    metadata_rows : TYPE,Int optional
        DESCRIPTION. The default is 0. Rows to read to create the metadata   
        
    Returns
    -------
    dataframe_list : TYPE List 
        DESCRIPTION. List of dataframes from the files
    filenames : TYPE List
        DESCRIPTION. Filenames obtained
    metadata_list : TYPE dict
        DESCRIPTION. List of Metadata dictionaries. In the original file, metadata must be 2 columns.
    """
    
    filenames = os.listdir(path) #Create a list with all the file names
   
    if sort == True:
        filenames.sort(key=lambda x: os.path.getmtime(path + "/" + x)) #sort by creation time 

    #create list to fill with the data
    dataframe_list = []
    metadata_list = []
    
    for name in filenames:
        #Read CSV into pd.Dataframe
        temp_df = pd.read_csv(path + "/" + name, skiprows = skip_rows, skipfooter = skip_footer) 
        dataframe_list.append(temp_df) #Append the df to the list
        #Read the metadata and create the df
        temp_metadata = pd.read_csv(path + "/" + name, 
                                    nrows = metadata_rows, index_col = False, header = None, names = ["1", "2"]) 
        #Transfor the df into a dictionary
        metadata = pd.Series(temp_metadata["2"].values, index = temp_metadata["1"]).to_dict()
        metadata_list.append(metadata) #Append the dict to the list 
        
    return dataframe_list, filenames, metadata_list 

path = "C:/Users/Cristian/OneDrive - Universidad de Oviedo (1)/Doctorado/Calculos 2025/20250909_suavizador_medidas.b/Lineascsv"

dataframe_list, filenames, metadata_list = load_files(path, skip_rows = 3, skip_footer =  1, metadata_rows = 3)

#%%

def find_nearest(array, value):
    """
    Find the index and the value most proximate of a certain value given

    Parameters
    ----------
    array : array in wich you will search
    value : value you want to search

    Returns
    -------
    idx : index of the value most proximate to value
    

    """
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    
    return idx, array[idx]

def orderOfMagnitude(number):
    return math.floor(math.log(number, 10))


titles = ["10 $\mu$m, 1 Hz, 0°",
          "10 $\mu$m, 10 Hz, 0°",
          "20 $\mu$m, 1 Hz, 0°",
          "20 $\mu$m, 10 Hz, 0°",
          "30 $\mu$m, 1 Hz, 0°",
          "30 $\mu$m, 10 Hz, 0°",
          "40 $\mu$m, 1 Hz, 0°",
          "40 $\mu$m, 10 Hz, 0°",        
          "10 $\mu$m, 1 Hz, 10°",
          "10 $\mu$m, 10 Hz, 10°",
          "20 $\mu$m, 1 Hz, 10°",
          "20 $\mu$m, 10 Hz, 10°",
          "30 $\mu$m, 1 Hz, 10°",
          "30 $\mu$m, 10 Hz, 10°",
          "40 $\mu$m, 1 Hz, 10°",
          "40 $\mu$m, 10 Hz, 10°",        
          "10 $\mu$m, 1 Hz, 20°",
          "10 $\mu$m, 10 Hz, 20°",
          "20 $\mu$m, 1 Hz, 20°",
          "20 $\mu$m, 10 Hz, 20°",
          "30 $\mu$m, 1 Hz, 20°",
          "30 $\mu$m, 10 Hz, 20°",
          "40 $\mu$m, 1 Hz, 20°",
          "40 $\mu$m, 10 Hz, 20°",        
          "10 $\mu$m, 1 Hz, 30°",
          "10 $\mu$m, 10 Hz, 30°",
          "20 $\mu$m, 1 Hz, 30°",
          "20 $\mu$m, 10 Hz, 30°",
          "30 $\mu$m, 1 Hz, 30°",
          "30 $\mu$m, 10 Hz, 30°",
          "40 $\mu$m, 1 Hz, 30°",
          "40 $\mu$m, 10 Hz, 30°",        
          "10 $\mu$m, 1 Hz, 40°",
          "10 $\mu$m, 10 Hz, 40°",
          "20 $\mu$m, 1 Hz, 40°",
          "20 $\mu$m, 10 Hz, 40°",
          "30 $\mu$m, 1 Hz, 40°",
          "30 $\mu$m, 10 Hz, 40°",
          "40 $\mu$m, 1 Hz, 40°",
          "40 $\mu$m, 10 Hz, 40°",
          ]

savetitles = ["10 um, 1 Hz, 0°",
          "10 um, 10 Hz, 0°",
          "20 um, 1 Hz, 0°",
          "20 um, 10 Hz, 0°",
          "30 um, 1 Hz, 0°",
          "30 um, 10 Hz, 0°",
          "40 um, 1 Hz, 0°",
          "40 um, 10 Hz, 0°",        
          "10 um, 1 Hz, 10°",
          "10 um, 10 Hz, 10°",
          "20 um, 1 Hz, 10°",
          "20 um, 10 Hz, 10°",
          "30 um, 1 Hz, 10°",
          "30 um, 10 Hz, 10°",
          "40 um, 1 Hz, 10°",
          "40 um, 10 Hz, 10°",        
          "10 um, 1 Hz, 20°",
          "10 um, 10 Hz, 20°",
          "20 um, 1 Hz, 20°",
          "20 um, 10 Hz, 20°",
          "30 um, 1 Hz, 20°",
          "30 um, 10 Hz, 20°",
          "40 um, 1 Hz, 20°",
          "40 um, 10 Hz, 20°",        
          "10 um, 1 Hz, 30°",
          "10 um, 10 Hz, 30°",
          "20 um, 1 Hz, 30°",
          "20 um, 10 Hz, 30°",
          "30 um, 1 Hz, 30°",
          "30 um, 10 Hz, 30°",
          "40 um, 1 Hz, 30°",
          "40 um, 10 Hz, 30°",        
          "10 um, 1 Hz, 40°",
          "10 um, 10 Hz, 40°",
          "20 um, 1 Hz, 40°",
          "20 um, 10 Hz, 40°",
          "30 um, 1 Hz, 40°",
          "30 um, 10 Hz, 40°",
          "40 um, 1 Hz, 40°",
          "40 um, 10 Hz, 40°",
          ]


class chronogram():
    def __init__(self, dataframe, Tini_bkg = 0, Tend_bkg = 2,  Tini = 5, Tend = 100, metadata = {}):
        """
           Create the class chronogram in wich the chronogram data of a quadrupole is stored and treated.
    
           Parameters
           ----------
           dataframe : TYPE Pandas.DataFrame
               DESCRIPTION. Dataframe with the data [Columns name of the isotope]
           Tini_bkg : TYPE, optional Int
               DESCRIPTION. The default is 0.Time start of the background
           Tend_bkg : TYPE, optional Int
               DESCRIPTION. The default is 2. Time end of the background
           Tini : TYPE, optional 
               DESCRIPTION. The default is 5. Time start of the measurement
           Tend : TYPE, optional
               DESCRIPTION. The default is 100. Time end of the measurement
    
           Returns
           -------
           None.

        Create the class chronogram in wich the chronogram data of a quadrupole is stored and treated.

        Parameters
        ----------
        dataframe : TYPE Pandas.DataFrame
            DESCRIPTION. Dataframe with the data [Columns name of the isotope]
        Tini_bkg : TYPE, optional Int
            DESCRIPTION. The default is 0.Time start of the background
        Tend_bkg : TYPE, optional Int
            DESCRIPTION. The default is 2. Time end of the background
        Tini : TYPE, optional 
            DESCRIPTION. The default is 5. Time start of the measurement
        Tend : TYPE, optional
            DESCRIPTION. The default is 100. Time end of the measurement

        Returns
        -------
        None.

        """
        #Create list to fill
        Mass_list = []
        isotope_list = []
        noise_list = []
        Intensity = []
        bkg_list = []
        Intensity_mean = []
        std_list = []
        
        #execution
        #t in s for the start of background
        index_Blank_left, _ = find_nearest(dataframe["Time [Sec]"].values, Tini_bkg)
        #t in s for the end of background
        index_Blank_rigth,_ = find_nearest(dataframe["Time [Sec]"].values, Tend_bkg) 
        
        index_left, _ = find_nearest(dataframe["Time [Sec]"].values, Tini) #t in s for the start of signal
        index_rigth,_ = find_nearest(dataframe["Time [Sec]"].values, Tend) #t in s for the end of signal
        
        total_ion =  np.sum(dataframe.values[:, 1:], axis = 1) #Sum all the intensities into a total ion signal
        total_ion = total_ion - np.mean(total_ion[index_Blank_left:index_Blank_rigth]) #subtract the background
        
        
        
        
        for isotopecps in dataframe.columns[1:]:
            Mass = int("".join([i for i in isotopecps if i.isdigit()])) #obtain mass of the isotope
            Mass_list.append(Mass) 
            isotope_list.append(isotopecps)

            #background
            aux_bkg = np.copy(dataframe[isotopecps].values)
            bkg = np.nanmean(aux_bkg[index_Blank_left:index_Blank_rigth])
            bkg_std = np.nanstd(aux_bkg[index_Blank_left:index_Blank_rigth])
            bkg_list.append(bkg)
            
            noise = np.sqrt(bkg_std)  
            noise_list.append(noise)
            
            
            #signal
            #obtain the Intensity for each isotope
            Int_aux = np.sum(dataframe[isotopecps].values[index_left:index_rigth]-bkg) 
            Intensity.append(Int_aux)
        
            mean_aux = np.nanmean(dataframe[isotopecps].values[index_left:index_rigth]- bkg)
            std_aux = np.nanstd(dataframe[isotopecps].values[index_left:index_rigth]- bkg)
            Intensity_mean.append(mean_aux)
            std_list.append(std_aux)
            
            
        
        #properties of the objet
        self.dataframe = dataframe
        self.isotopes = isotope_list    
        self.mass = Mass_list
        self.Intensity = pd.DataFrame(data = [Intensity], columns = self.isotopes)
        self.background = pd.DataFrame(data = [bkg_list], columns = self.isotopes)
        self.noise = pd.DataFrame(data = [noise_list], columns = self.isotopes) 
        self.total_ion = total_ion 
        self.Intensity_mean = pd.DataFrame(data = [Intensity_mean], columns = self.isotopes)
        self.Signal_std = pd.DataFrame(data = [std_list], columns = self.isotopes)
        self.T_ini = Tini
        self.T_end = Tend
        self.metadata = metadata
        
        
        
        
        
        
    def ratio_iso(self, isotope):
        """
        Calculate the ratio of all isotopes measured divided by the selected one

        Parameters
        ----------
        isotope : TYPE
            DESCRIPTION.

        Returns
        -------
        None.

        """
        
        #Reshape the array due to dimension problems
        aux = np.reshape(self.dataframe[isotope].values-self.background[isotope].values, 
                         (len(self.dataframe[isotope].values), 1)) 
        aux[aux <= 0] = np.nan #eliminate values under 0
        ratio_iso = (self.dataframe.values[:, 1:]-self.background.values)/aux #calculate the ratio
        ratio_iso[ratio_iso <= 0] = np.nan #eliminate values under 0
        
        #Reshape the array due to dimension problems
        aux_time = np.reshape(self.dataframe["Time [Sec]"].values, (len(self.dataframe["Time [Sec]"].values),1))
        #Concatenate the time with the data
        aux_ratio = np.concatenate([aux_time, ratio_iso], axis = 1)
        
        index_ini, _ = find_nearest(self.dataframe["Time [Sec]"], self.T_ini)
        index_end, _ = find_nearest(self.dataframe["Time [Sec]"], self.T_end)
        
        #Create the ratio df and calculate the std
        ratio = pd.DataFrame(data = aux_ratio, columns = self.dataframe.columns)
        ratio.replace(np.inf, np.nan, inplace = True) #eliminate inf
        self.ratio = ratio
        
        ratio_std = np.nanstd(ratio.values[index_ini:index_end, 1:], axis = 0)
        self.ratio_std = pd.DataFrame(data = [ratio_std], columns = self.dataframe.columns[1:])

    def plot(self, isotope, color = "b", ini_lim = 0, end_lim =  15):
        """
        Plot the transient signal of an isotope

        Parameters
        ----------
        isotope : TYPE
            DESCRIPTION.
        color : TYPE, optional
            DESCRIPTION. The default is "b".

        Returns
        -------
        None.

        """
        

        # fig, ax = plt.subplots()
        
        plt.title(isotope)
        plt.xlim([ini_lim, end_lim])
        plt.ticklabel_format(axis= "y", scilimits = (0,0))
        plt.xlabel("Time (s)")

        plt.plot(self.dataframe["Time [Sec]"].values, self.dataframe[isotope].values, color = color)
        try:
            mag = orderOfMagnitude(np.max(self.dataframe[isotope].values)) #obtain the magnitude
        except:
            mag = 0
        ax.yaxis.get_offset_text().set_visible(False)
        plt.ylabel(f"Intensity (10 $^{{{mag}}}$  a.u.)") 
        
    def plot_ratio(self, isotope, color = "b", ini_lim = 0, end_lim =  16, Tini = 0, Tend = 1e3, title = "", normalized = False):
        
        """
        Plot the ratio of an isotope divided by the one used in func: chronogram.ratio_iso()

        Parameters
        ----------
        isotope : TYPE
            DESCRIPTION.
        color : TYPE, optional
            DESCRIPTION. The default is "b".

        Returns
        -------
        None.

        """
        
        index_ini, _ = find_nearest(self.ratio["Time [Sec]"], Tini)
        index_end, _ = find_nearest(self.ratio["Time [Sec]"], Tend)
        # print([index_std_ini,index_std_end])
        
        # fig, ax = plt.subplots()
        plt.title(title)
        plt.xlim([ini_lim, end_lim])
        # plt.ticklabel_format(axis= "y", scilimits = (0,0))
        plt.xlabel("Time (s)")
          
 
        if normalized == True:
            plt.plot(self.ratio["Time [Sec]"].values[index_ini:index_end],
                 self.ratio[isotope].values[index_ini:index_end]/
                 np.nanmax(self.ratio[isotope].values[index_ini:index_end]), color = color)

            
            plt.ylabel("Ratio (norm)")
            
        else:
            plt.plot(self.ratio["Time [Sec]"].values[index_ini:index_end],
                 self.ratio[isotope].values[index_ini:index_end], color = color)
            try:
                mag = orderOfMagnitude(np.max(self.ratio[isotope].values)) #obtain the magnitude
                plt.ylabel(f"Ratio (10 $^{{{mag}}})")
            except:
                mag = 0
                plt.ylabel("Ratio")
            
#%%   
  
chronogram_list = []

cmap = matplotlib.colormaps['CMRmap']
a = np.linspace(0, 1, 6)
col = cmap(a)

aux_df = []
ratio_std_df = pd.DataFrame([])
mean_df = pd.DataFrame([])

select = ["Li7", "Th232", "U238"]


for i, df in enumerate(dataframe_list):
    #Create the chronogram objetc
    chro = chronogram(df, Tini_bkg = 0.2, Tend_bkg = 2.8,  Tini = 5, Tend = 13, metadata = metadata_list[i]) 
    chro.ratio_iso("U238") #calculate the ratio
    chronogram_list.append(chro) #save the chronogram in a list
    
    fig, ax = plt.subplots() #Create a window to plot
    #Plot all the isotopes together
    for j, isotope in enumerate(select):
        chro.plot_ratio(isotope, ini_lim = 5, end_lim =  13, Tini = 5, Tend = 13, title = titles[i], color = col[j], 
                        normalized = True)

   
    plt.legend(select)
    plt.savefig(f"C:/Users/Cristian/OneDrive - Universidad de Oviedo (1)/Doctorado/Calculos 2025/Suavizador cuadrupolo/{savetitles[i]}_3.png")

    ratio_std_df = pd.concat([ratio_std_df, chro.ratio_std])
    mean_df = pd.concat([mean_df, chro.Intensity_mean])
   

#%%
savetitle = ["10 um 1 Hz",
          "10 um 10 Hz",
          "20 um 1 Hz",
          "20 um 10 Hz",
          "30 um 1 Hz",
          "30 um 10 Hz",
          "40 um 1 Hz",
          "40 um 10 Hz",  
          ]


titles_ = ["10 $\mu$m 1 Hz",
          "10 $\mu$m 10 Hz",
          "20 $\mu$m 1 Hz",
          "20 $\mu$m 10 Hz",
          "30 $\mu$m 1 Hz",
          "30 $\mu$m 10 Hz",
          "40 $\mu$m 1 Hz",
          "40 $\mu$m 10 Hz",            
          ]

#Create an array of 40 elements
micras = np.linspace(0, 39, 40)
micras = np.reshape(micras, (5, 8)).astype(int) #trasnform float to int. Onle integers can be index
x = np.linspace(0, 4, 5) #array with the ticks to plot

for k in range(0, np.shape(micras)[1]):
    fig, ax = plt.subplots()
    column = micras[:, k]
    for j, isotope in enumerate(ratio_std_df.columns):
        plt.plot(x, ratio_std_df[isotope].values[column]/mean_df[isotope].values[column], "x--", color = col[j])
        
    plt.xticks(x)
    ax.set_xticklabels(["0", "10", "20", "30", "40"])    
    ax.yaxis.get_offset_text().set_visible(False)
    mag = orderOfMagnitude(np.max(ratio_std_df.values/mean_df.values))
    plt.xlabel("Degrees (°)")
    # plt.ylabel(f"std/mean")
    plt.ylabel(f"std/mean ($\cdot$10$^{{{mag}}}$)")
    plt.ticklabel_format(axis= "y", scilimits = (0,0))    
    plt.legend(ratio_std_df.columns)
    plt.title(titles_[k])
    plt.savefig(f"C:/Users/Cristian/OneDrive - Universidad de Oviedo (1)/Doctorado/Calculos 2025/Suavizador cuadrupolo/ratios/{savetitle[k]}_uranio.png")

#%%
select = ["Li7", "Th232", "U238"]
cmap = matplotlib.colormaps['CMRmap']
a = np.linspace(0, 1, 6)
colors = cmap(a)


for i, df in enumerate(dataframe_list):
    fig, ax = plt.subplots()
    for j, iso in enumerate(select):
        chronogram_list[i].plot(iso, color = colors[j])
        
    plt.title(titles[i])
    plt.legend(select)
    ax.yaxis.get_offset_text().set_visible(False)
    plt.savefig(f"C:/Users/Cristian/OneDrive - Universidad de Oviedo (1)/Doctorado/Calculos 2025/Suavizador cuadrupolo/plot/{savetitles[i]}.png")