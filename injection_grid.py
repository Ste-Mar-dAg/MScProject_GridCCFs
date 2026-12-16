import os
import sys
import re
import subprocess
import shutil

import numpy as np
import pandas as pd
import scipy as sp
import matplotlib.pyplot as plt

from plot import plotting

def get_injected_data(species, min_vmr, max_vmr, best_params):
    """Injects a grid of models into the data and compare each newly made set of data 
    to the corresponding models to find the minimum and maximum VMR we can detect for 
    a given species. Takes the name of the species as a string (species), the minimum 
    and maximum VMRs to test as two floats (min_vmr, max_vmr) and the temperature, 
    radius, opacity, limb darkening and rotational velocity as a dictionnary (best_params)"""

    # Initialise
        # Get the save path
    RESDIRPATH = f"results/injections/"

        # Make the VMR grid
    vmr_lst = np.linspace(min_vmr, max_vmr, 10)

        # Create the saving folders
    RESDIRPATH_INJECT = RESDIRPATH+f"injection_{species}/"
    os.makedirs(RESDIRPATH_INJECT, exist_ok=True)

    # First, get all the models we need
    MOD_PARAMS = {"PLANET": "bet Pic c",
                    "WL_RANGE": "1900,5530",
                    "T_INT": str(best_params["Tint"]),
                    "RADIUS": str(best_params["radius"]),
                    "LOG_G": 4.24,
                    "K_IR": str(best_params["kIR"]),
                    "EPSILON": str(best_params["epsilon"]),
                    "RV": str(best_params["rot"]),
                    "STARFILE": "data/bPic1AUSpec_extrawidecut.dat",
                    "SHOW": 0}

        # And prepare where to save them
    RESDIRPATH_MODS = RESDIRPATH_INJECT+"models/"
    os.makedirs(RESDIRPATH_MODS, exist_ok=True)
    os.makedirs(RESDIRPATH_MODS+"logs", exist_ok=True)

        # Then make them all
    for vmr in vmr_lst:
        logfilename = "log-"
        for param in MOD_PARAMS.keys:
            logfilename = logfilename+str(param)+"_"+str(MOD_PARAMS[param])+"-"
        path_to_log = RESDIRPATH_MODS+"logs/"+logfilename+".txt"

                    # Call the cmd line for this set of parameters
        cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                            "--f", RESDIRPATH_MODS,
                            "--planet", f"{MOD_PARAMS["PLANET"]}",
                            "--wl_range", f"{MOD_PARAMS["WL_RANGE"]}",
                            "--species", f"{species}",
                            "--vmr", f"{vmr}",
                            "--T_int", f"{MOD_PARAMS['T_INT']}",
                            "--radius", f"{MOD_PARAMS["RADIUS"]}",
                            "--log_g", f"{MOD_PARAMS["LOG_G"]}",
                            "--k_IR", f"{MOD_PARAMS['K_IR']}",
                            "--rot", f"{MOD_PARAMS["RV"]}",
                            "--epsilon", f"{MOD_PARAMS["EPSILON"]}",
                            "--star_file", f"{MOD_PARAMS["STARFILE"]}",
                            "--show", f"{MOD_PARAMS["SHOW"]}"]
        
            # And save stdout to our log file
        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
        with open(path_to_log, "w") as f:
            temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in temp.stdout:
                f.write(ansi_escape.sub("", line))
                print(line)
            stp = temp.wait()
            if stp != 0:
                print("create_models error")
                exit()

    # Then create the new injected data for each model
        # Get the models
    all_mods = os.listdir(RESDIRPATH_MODS)
    all_mods.remove("logs")

    os.makedirs(RESDIRPATH_INJECT+"logs", exist_ok=True)

        # Set up the other parameters
    INJECT_PARAMS = {"LABEL": species,
                     "ORIGIN_FOLDER": "data/",
                     "SAVE_FOLDER":RESDIRPATH_INJECT,
                     "ANTI_FILE":"postavg_planet_spectrum_bgsub_anti_nomodel_1_preprocessed_allspectra.dat",
                     "RADIUS":best_params["RADIUS"],
                     "TRIGGER_NEXT":0,
                     "SUBSTRACT":0,
                     "SHOW":0}

    for mod in all_mods:
        # Set up the log
        logfilename= "log"+mod.replace(".csv", ".txt")
        path_to_log = RESDIRPATH_INJECT+"logs/"+logfilename
        save_folder_name = mod.split(".")[0]

        # Call the cmd line for this set of parameters
        cmd = [sys.executable, "-u", "code/Python_Script/scripts/pseudo_injection.py",
                            "--label", f"{INJECT_PARAMS["LABEL"]}",
                            "--origin_folder", f"{INJECT_PARAMS["ORIGIN_FOLDER"]}",
                            "--save_folder", f"{INJECT_PARAMS["SAVE_FOLDER"]}"+save_folder_name,
                            "--model", f"{RESDIRPATH_MODS+mod}",
                            "--anti_file", f"{INJECT_PARAMS["ANTI_FILE"]}",
                            "--radius", f"{INJECT_PARAMS["RADIUS"]}",
                            "--trigger_next", f"{INJECT_PARAMS["TRIGGER_NEXT"]}",
                            "--substract", f"{INJECT_PARAMS["SUBSTRACT"]}",
                            "--show", f"{INJECT_PARAMS["SHOW"]}"
                            ]
        
            # And save stdout to our log file
        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
        with open(path_to_log, "w") as f:
            temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in temp.stdout:
                f.write(ansi_escape.sub("", line))
                print(line)
            stp = temp.wait()
            if stp != 0:
                print("create_models error")
                exit()

        #putting the model and the data created from it in the same place for easier handling
        shutil.move(RESDIRPATH_MODS+mod, INJECT_PARAMS["SAVE_FOLDER"]+save_folder_name+mod)


    # Once we have all the data, we can use weighted_ccf to compare the model and data
    WEIGHT_PARAMS = {"MIN_RV":0.5,
                    "VEL_LINSPACE":"-300,300,601",
                    "ERR_WEIGHT":1,
                    "ANTI_SNR":1,
                    "SHOW":0}

    # Create a file to store all of this in it
    with open(RESDIRPATH_INJECT+"all_SNR.txt", 'w') as new_allSNRs:
        new_allSNRs.write("wl_range species vmr T_int radius log_g k_IR rot epsilon model_planet min_rv vel_linspace err_weight anti_SNR weight_show peak_width CCF_peak anti_CCF_SNR CCF_SNR\n")

    os.makedirs(RESDIRPATH_INJECT+"ccfs/", exist_ok=True)

        # Get the datafile and the spectra
    all_folders = os.listdir(INJECT_PARAMS["SAVE_FOLDER"])
    for dir in all_folders:
        files = os.listdir(INJECT_PARAMS["SAVE_FOLDER"]+dir)
        for f in files:
            if "prt-flux" in f:
                mod = f
            if "postavg" in f and "anti" not in f and ".csv" in f:
                spectrum = f

        # Set up the log
        logfilename = "weighting"+mod.split(".")[0]
        path_to_log = INJECT_PARAMS["SAVE_FOLDER"]+dir+logfilename+".txt"

        with open(RESDIRPATH_INJECT+"all_SNR.txt", "a") as SNR_FILE:
            SNR_FILE.write("interp ")
            for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                SNR_FILE.write(f"{m} ")
            for par in WEIGHT_PARAMS.keys():
                SNR_FILE.write(f"{WEIGHT_PARAMS[par]} ")

                            
        with open(INJECT_PARAMS["SAVE_FOLDER"]+dir+"obs_cut.txt", "a") as file:
            file.write(f"{logfilename}\n")

        # Call the cmd line for this set of parameters
        cmd = [sys.executable, "-u", "code/Python_Script/scripts/weighted_ccf.py", 
                            "--f", f"{INJECT_PARAMS["SAVE_FOLDER"]+dir+spectrum}", 
                            "--model", f"{INJECT_PARAMS["SAVE_FOLDER"]+mod}",
                            "--save_f", f"{RESDIRPATH_INJECT+"ccfs/"+logfilename}",
                            "--min_rv", f"{WEIGHT_PARAMS["MIN_RV"]}",
                            f"--vel_linspace={WEIGHT_PARAMS["VEL_LINSPACE"]}",
                            "--err_weight", f"{WEIGHT_PARAMS["ERR_WEIGHT"]}",
                            "--anti_SNR", f"{WEIGHT_PARAMS["ANTI_SNR"]}",
                            "--show", f"{WEIGHT_PARAMS["SHOW"]}"]

        # And store the results in the log file
        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
        with open(path_to_log, "w") as f:
            temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in temp.stdout:
                f.write(ansi_escape.sub("", line))
                print(line)
        stp = temp.wait()
        if stp != 0:
            print("weighting error")
            exit()

        # Then plot it
        plotting(RESDIRPATH_INJECT+dir, RESDIRPATH_INJECT+"plots/", RESDIRPATH_INJECT, RESDIRPATH_INJECT)

def get_fit(species):
    """Once we have a first set of SNR from the grid created by "get_injected_data", find a best fit
    with a 3rd order polynomial and fit it to both the SNR and the anti SNR, then find the minimum and
    maximum VMRs at which the difference between SNR and anti SNR is larger than 4. Takes only the
    species as an argument, but needs to be launched from the same place as get_injected_data to
    run properly."""

    # Initialise
    RESDIRPATH = "results/injections"

        # Find the computed numbers
    RESDIRPATH_INJECT = f"results/injections/injection_{species}/"
    ALLNBS_FILE = pd.read_csv(RESDIRPATH_INJECT+"all_SNR.txt", sep=" ")

    reduced_frame = pd.DataFrame()
    reduced_frame["VMR"] = ALLNBS_FILE["vmr"]
    reduced_frame["anti_CCF_SNR"] = ALLNBS_FILE["anti_CCF_SNR"]
    reduced_frame["CCF_SNR"] = ALLNBS_FILE["CCF_SNR"]

        # Weight them with the difference between the signal and the noise to get a better fit
    SNR_diff = abs(reduced_frame["CCF_SNR"] - reduced_frame["anti_CCF_SNR"])
    SNR_weights = [(diff - min(SNR_diff))/(max(SNR_diff) - min(SNR_diff)) for diff in SNR_diff]
    reduced_frame["weighted_SNR"] = reduced_frame["CCF_SNR"]*SNR_weights
    reduced_frame["weighted_anti_SNR"] = reduced_frame["anti_CCF_SNR"]*SNR_weights

        # Fit a polynomial to the data
    POLY_FIRST_GUESS_SNR = (5, 5, 5, 5)
    POLY_FIRST_GUESS_ANTI = (2, 2, 2, 2)
    
    best_fit_SNR, SNR_cov = sp.optimize.curve_fit(order2_poly, reduced_frame["VMR"], reduced_frame["weighted_SNR"], POLY_FIRST_GUESS_SNR, maxfev=50000)
    best_fit_anti_SNR, anti_SNR_cov = sp.optimize.curve_fit(order2_poly,reduced_frame["VMR"], reduced_frame["weighted_anti_SNR"], POLY_FIRST_GUESS_ANTI, maxfev=500000)

    lst_VMRs = np.linspace(min(reduced_frame["VMR"]), max(reduced_frame["VMR"]), 100)
    SNR_fitted_poly = order2_poly(lst_VMRs, *best_fit_SNR)
    anti_SNR_fitted_poly = order2_poly(lst_VMRs, *best_fit_anti_SNR)


    # Plot it
    fig, ax1 = plt.subplots(1,1)

    ax1.grid(alpha=0.3)

    ax1.scatter(reduced_frame["VMR"], reduced_frame["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")
    ax1.scatter(reduced_frame["vmr"], reduced_frame["anti_CCF_SNR"], color="darkred", marker=".", s=3, 
                label="anti SNR")

    ax1.plot(lst_VMRs, SNR_fitted_poly, color="green", label="poly fit SNR")
    ax1.plot(lst_VMRs, anti_SNR_fitted_poly, color="red", label="poly fit anti SNR")

    ax1.scatter(reduced_frame["VMR"], reduced_frame["weighted_SNR"], color="green", marker="+", linewidth=1, 
                label="weighted SNR")
    ax1.scatter(reduced_frame["VMR"], reduced_frame["weighted_anti_SNR"], color="red", marker="+", linewidth=1, 
                label="weighted anti SNR")

    ax1.set_xlabel(r"VMR ($kg/m^3$)")
    ax1.set_ylabel("SNR")

    ax1.set_xscale("log")

    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    fig.savefig(f"{RESDIRPATH_INJECT}best_obs_fitting.pdf", dpi=300, bbox_inches="tight")
    plt.close()

    # Now we need to find out what it the maximum and minimum VMR we would be able to observe
    # We want the minimum vmr with a difference of more than 4 between anti CCF and CCF
    # And the maximum vmr with a difference of more than 4 between them
    fitted_SNR_diff = SNR_fitted_poly - anti_SNR_fitted_poly
    mask = fitted_SNR_diff > 4

    min_VMR_ind = np.argmin(lst_VMRs[mask])
    max_VMR_ind = np.argmax(lst_VMRs[mask])

    with open(RESDIRPATH+"inject_results.txt", "a") as res:
        res.write(f"{species} {lst_VMRs[min_VMR_ind]} {lst_VMRs[max_VMR_ind]} "
                  f"{SNR_fitted_poly[min_VMR_ind]} {SNR_fitted_poly[max_VMR_ind]} "
                  f"{anti_SNR_fitted_poly[min_VMR_ind]} {anti_SNR_fitted_poly[max_VMR_ind]}\n")




def order2_poly(x, a, b, c, d):
    """Given a set of data points x and constants a, b, c and d, returns a 3rd order polynomial"""
    return a*x**3 + b*x**2 + c*x + d

if __name__ == "__main__":
    # Initialise the results file
    with open("results/injections/inject_results.txt", "w") as res:
        res.write(f"species min_vmr max_vmr min_SNR max_SNR min_anti_SNR max_anti_SNR\n")

    # Initialise the fitting
    spec = "CH4"
    min_vmr = 1e-8
    max_vmr = 1e-2
    best_params = {"Tint":768.68,
                   "kIR":0.03,
                   "radius":1.2,
                   "epsilon":,
                   "rot":
                   }

    # Run everything
    get_injected_data(spec, min_vmr, max_vmr, best_params)
    get_fit(spec)