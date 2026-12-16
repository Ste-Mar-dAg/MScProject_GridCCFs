import tomllib
import os
import re
import shutil
import sys
import subprocess
import fnmatch

import pandas as pd
import numpy as np
import scipy as sp
import itertools as it
import matplotlib.pyplot as plt

from plot import plotting

def get_best_paramset_Tint_kIR():
    """Takes pre-computed SNRs and anti-SNRs and the parameters they were calculated from, then 
    finds a best fit for the temperature (Tint) and the opacity (kIR) and re-runs models around
    that best fit until the maximum found from the fits vary by less than a certain number between
    runs. Return the best fit values for Tint and kIR."""

    #Loading the interpolation parameters
    PARAMFILE = open("code/GridandPlot/params.toml", "rb")
    PARAMS = tomllib.load(PARAMFILE)

    RESDIRPATH_INTERP = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/"

    os.makedirs(RESDIRPATH_INTERP+"plots/", exist_ok=True)
    os.makedirs(RESDIRPATH_INTERP+"best_fit_plots/", exist_ok=True)
    os.makedirs(RESDIRPATH_INTERP+"new_weightings/", exist_ok=True)

        # To do only if this is the first run, or we will overwrite things
    if "best_fits_Tint_kIR.txt" not in os.listdir(RESDIRPATH_INTERP):
        with open(RESDIRPATH_INTERP+"best_fits_Tint_kIR.txt", "w") as file:
            file.write("Tint kIR best_diff predicted_SNR\n")

        #Copy the data to our new folder to append to it with new models and open that new version
        prev_allSNRs = open(f"results/{PARAMS["saving_info"]["resdirname"]}/weighting/all_SNR.txt", "r")
        with open(RESDIRPATH_INTERP+"new_weightings/all_SNR.txt", 'w') as new_allSNRs:
            new_allSNRs.write("origin cut_telluric std_treshold peak_width crop_nm wl_range species vmr T_int radius log_g k_IR rot epsilon model_planet min_rv vel_linspace err_weight anti_SNR weight_show peak_width CCF_peak anti_CCF_SNR CCF_SNR\n")
            c=0
            for line in prev_allSNRs:
                if c!=0:
                    new_allSNRs.write(f"grid {line}")
                c+=1
        prev_allSNRs.close()
        del c
            
    #Initialise the loop
    tolTint = 50
    tolkIR = 0.5
    nb_iter = 13
    while tolTint > 11 and tolkIR > 0.05 or nb_iter < 14:
        with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
            log.write(f"Starting iteration for T_int and k_IR number {nb_iter}\n")

        #Initialisation
            #Collect the new data
        data = pd.read_csv(RESDIRPATH_INTERP+"new_weightings/all_SNR.txt", sep=" ")
        reduced_frame = pd.DataFrame()
        reduced_frame["T_int"] = data["T_int"]
        reduced_frame["k_IR"] = data["k_IR"]
        reduced_frame["anti_CCF_SNR"] = data["anti_CCF_SNR"]
        reduced_frame["CCF_SNR"] = data["CCF_SNR"]

        #Then get the different T_int and k_IR values
            # Get anti_CCF_SNR and CCF_SNR means for each pairs of values
        grouped_data_Tint_kIR = reduced_frame.groupby(["T_int", "k_IR"])        # Group the SNR and anti_SNR by values of Tint and kIR
        Tint_kIR_values = list(zip(*grouped_data_Tint_kIR.groups.keys()))       # Get the "keys", which are the values of k_IR and Tint

                # Make a new frame with those values 
        aveframe_Tint_kIR = pd.DataFrame({"T_int":Tint_kIR_values[0], "k_IR":Tint_kIR_values[1]})   
        aveframe_Tint_kIR["anti_CCF_SNR"] = list(grouped_data_Tint_kIR["anti_CCF_SNR"].mean())
        aveframe_Tint_kIR["CCF_SNR"] = list(grouped_data_Tint_kIR["CCF_SNR"].mean())

            #Then the temperatures contain letters, so pass them all through a regex string to get the actual values
        aveframe_Tint_kIR["T_int"] = [float(re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", val)[0]) for val in aveframe_Tint_kIR["T_int"]]

            #And weight the data with the difference between SNR and anti SNR to counteract the effects of the telluric lines
        SNR_diff = abs(aveframe_Tint_kIR["CCF_SNR"] - aveframe_Tint_kIR["anti_CCF_SNR"])
        SNR_weights = [(diff - min(SNR_diff))/(max(SNR_diff) - min(SNR_diff)) for diff in SNR_diff]
        aveframe_Tint_kIR["weighted_SNR"] = aveframe_Tint_kIR["CCF_SNR"]*SNR_weights
        aveframe_Tint_kIR["weighted_anti_SNR"] = aveframe_Tint_kIR["anti_CCF_SNR"]*SNR_weights

        # Fit a polynomial to the data
        POLY_FIRST_GUESS_SNR = (5, 5, 5, 5, 5, 5, 5, 5, 5)
        POLY_FIRST_GUESS_ANTI = (2, 2, 2, 2, 2, 2, 2, 2, 2)
        
        best_fit_SNR, SNR_cov = sp.optimize.curve_fit(D2_2order_poly, (np.array(aveframe_Tint_kIR["T_int"]), np.array(aveframe_Tint_kIR["k_IR"])), np.array(aveframe_Tint_kIR["weighted_SNR"]), POLY_FIRST_GUESS_SNR, maxfev=50000)
        best_fit_anti_SNR, anti_SNR_cov = sp.optimize.curve_fit(D2_2order_poly, (np.array(aveframe_Tint_kIR["T_int"]), np.array(aveframe_Tint_kIR["k_IR"])), np.array(aveframe_Tint_kIR["weighted_anti_SNR"]), POLY_FIRST_GUESS_ANTI, maxfev=500000)

        lst_T_int = np.linspace(min(aveframe_Tint_kIR["T_int"]), max(aveframe_Tint_kIR["T_int"]), 100)
        lst_k_IR = np.linspace(min(aveframe_Tint_kIR["k_IR"]), max(aveframe_Tint_kIR["k_IR"]), 100)
        Tints,kIRs = np.meshgrid(lst_T_int, lst_k_IR)
        SNR_fitted_poly = D2_2order_poly((Tints, kIRs), *best_fit_SNR).reshape(len(Tints), len(kIRs))
        anti_SNR_fitted_poly = D2_2order_poly((Tints, kIRs), *best_fit_anti_SNR).reshape(len(Tints), len(kIRs))

            #Get the maximums from the fit
        ind_best_SNR = [np.argmax(SNR_fitted_poly)//len(Tints), np.argmax(SNR_fitted_poly)%len(Tints)]
        ind_anti_best_SNR = [np.argmax(anti_SNR_fitted_poly)//len(Tints), np.argmax(anti_SNR_fitted_poly)%len(Tints)]
        best_SNR = SNR_fitted_poly[ind_best_SNR[0]][ind_best_SNR[1]]
        best_diff = np.max(abs(SNR_fitted_poly - anti_SNR_fitted_poly))   #this is to test that there is actually a signal
        best_Tint_from_SNR = Tints[ind_best_SNR[0]][ind_best_SNR[1]]
        best_kIR_from_SNR = kIRs[ind_best_SNR[0]][ind_best_SNR[1]]

            # Check that there actual is a signal and log it
        if best_diff < 4:
            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write(f"There is no clear signal for T_int and k_IR, maximum difference between SNR and anti-SNR : {best_diff}\n")

        with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
            log.write(f"{nb_iter}: best temperature is {best_Tint_from_SNR}, best opacity is {best_kIR_from_SNR} "
                          f"and the predicted SNR is {best_SNR}\n")
            log.write(f"Starting model run.\n")

        with open(RESDIRPATH_INTERP+"best_fits_Tint_kIR.txt", "a") as file:
            file.write(f"{best_Tint_from_SNR} {best_kIR_from_SNR} {best_diff} {best_SNR} {SNR_cov} {anti_SNR_cov}\n")

        # Plot this to keep a trace of it:
        fig, (ax1, ax2) = plt.subplots(2,1)

        ax1.grid(alpha=0.3)
        ax2.grid(alpha=0.3)

        ax1.scatter(aveframe_Tint_kIR["T_int"], aveframe_Tint_kIR["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")
        ax2.scatter(aveframe_Tint_kIR["k_IR"], aveframe_Tint_kIR["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")

        ax1.scatter(aveframe_Tint_kIR["T_int"], aveframe_Tint_kIR["anti_CCF_SNR"], color="darkred", marker=".", s=3, label="anti SNR")
        ax2.scatter(aveframe_Tint_kIR["k_IR"], aveframe_Tint_kIR["anti_CCF_SNR"], color="darkred", marker=".", s=3, label="anti SNR")

        ax1.plot(lst_T_int, SNR_fitted_poly[ind_best_SNR[0]][:], color="green", label="poly fit SNR")
        ax2.plot(lst_k_IR, SNR_fitted_poly[:][ind_best_SNR[1]], color="green", label="poly fit SNR")

        ax1.plot(lst_T_int, anti_SNR_fitted_poly[ind_anti_best_SNR[0]][:], color="red", label="poly fit anti SNR")
        ax2.plot(lst_k_IR, anti_SNR_fitted_poly[:][ind_best_SNR[1]], color="red", label="poly fit anti SNR")

        ax1.scatter(aveframe_Tint_kIR["T_int"], aveframe_Tint_kIR["weighted_SNR"], color="green", marker="+", linewidth=1, label="weighted SNR")
        ax2.scatter(aveframe_Tint_kIR["k_IR"], aveframe_Tint_kIR["weighted_SNR"], color="green", marker="+", linewidth=1, label="weighted SNR")

        ax1.scatter(aveframe_Tint_kIR["T_int"], aveframe_Tint_kIR["weighted_anti_SNR"], color="red", marker="+", linewidth=1,  label="weighted anti SNR")
        ax2.scatter(aveframe_Tint_kIR["k_IR"], aveframe_Tint_kIR["weighted_anti_SNR"], color="red", marker="+", linewidth=1, label="weighted anti SNR")

        ax1.set_xlabel("Temperature (K)")
        ax2.set_xlabel("Opacity (k_IR)")
        ax1.set_ylabel("SNR")
        ax2.set_ylabel("SNR")

        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        fig.savefig(f"{RESDIRPATH_INTERP}best_fit_plots/Tint_kIR_iter{nb_iter}.pdf", dpi=300, bbox_inches="tight")
        plt.close()

        #Then run the new models
        tolTint = abs(aveframe_Tint_kIR["T_int"][np.argmax(aveframe_Tint_kIR["CCF_SNR"])] - best_Tint_from_SNR)
        tolkIR = abs(aveframe_Tint_kIR["k_IR"][np.argmax(aveframe_Tint_kIR["CCF_SNR"])] - best_kIR_from_SNR)

            # Because things break down otherwise and tol should never be 0
        if tolkIR == 0:
            tolkIR = 0.5
        if tolTint == 0:
            tolTint = 40
        
            # New parameters to run with
        newTs = [best_Tint_from_SNR - 1.5*tolTint, best_Tint_from_SNR, best_Tint_from_SNR + 1.5*tolTint]
        newkIRs = [best_kIR_from_SNR - 1.05*tolkIR, best_kIR_from_SNR, best_kIR_from_SNR + 1.05*tolkIR]
        
            #We do not want to include impossible values
        if newTs[0] <= 500:
            newTs[0] = 500

        if newkIRs[0] <= 0:
            newkIRs[0] = 0
        if newkIRs[-1] >=1:
            newkIRs[-1] = 1

        lst_Ts_kIRs = list(it.product(newTs, newkIRs))

            # Other parameters
        other_params = {"PLANET": "bet Pic c",
                        "WL_RANGE": "1900,5530",
                        "SPECIES": "H2O,CO",
                        "VMR": "5e-2,5e-2",
                        "RADIUS": 1.2,
                        "LOG_G": 4.24,
                        "ROT": 5,
                        "EPSILON": 0.81,
                        "STARFILE": "data/bPic1AUSpec_extrawidecut.dat",
                        "SHOW": 0}

        path_to_alllog = RESDIRPATH_INTERP+"new_models/logs/"
        os.makedirs(path_to_alllog, exist_ok=True)
        
        if len(os.listdir(RESDIRPATH_INTERP+"new_models/")) < 2:
                #Initialisation
            nb = len(newkIRs) * len(newTs)
            count = 0
            for params_set in lst_Ts_kIRs:
                # Create log
                logfilename = "create_mod-Tint_"+str(params_set[0])+"-kIR_"+str(params_set[1])+"-"
                for key in list(other_params.keys())[:8]:
                    logfilename = logfilename+"-"+key+"_"+str(other_params[key])

                path_to_log = path_to_alllog+logfilename+".txt"       # Where the logfile will be saved

                all_logs = os.listdir(path_to_alllog)
                if logfilename in all_logs:
                    with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                        log.write(f"Model {logfilename} already exists.\n")
                    continue

                
                # Call the cmd line for this set of parameters
                cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                                    "--f", RESDIRPATH_INTERP+"new_models/",
                                    "--planet", f"{other_params["PLANET"]}",
                                    "--wl_range", f"{other_params["WL_RANGE"]}",
                                    "--species", f"{other_params["SPECIES"]}",
                                    "--vmr", f"{other_params['VMR']}",
                                    "--T_int", f"{params_set[0]}",
                                    "--radius", f"{other_params["RADIUS"]}",
                                    "--log_g", f"{other_params["LOG_G"]}",
                                    "--k_IR", f"{params_set[1]}",
                                    "--rot", f"{other_params["ROT"]}",
                                    "--epsilon", f"{other_params["EPSILON"]}",
                                    "--star_file", f"{other_params["STARFILE"]}",
                                    "--show", f"{other_params["SHOW"]}"]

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
                count+=1
                print(f"Model {count}/{nb} done.")


        with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
            log.write("Starting weighting run.\n")
        
        #Once they are all done running
        #Run against the data using weighting
        RESDIRPATH_WEIGHT = RESDIRPATH_INTERP+"new_weightings/"
        os.makedirs(RESDIRPATH_WEIGHT, exist_ok=True)
        os.makedirs(RESDIRPATH_WEIGHT+"ccfs", exist_ok=True)

        RESDIRPATH_PREPROC = f"results/{PARAMS["saving_info"]["resdirname"]}/preprocess/"
        RESDIRPATH_MODS = RESDIRPATH_INTERP+"new_models/"
    
        datadirs = os.listdir(RESDIRPATH_PREPROC)
        datadirs.remove("logs")
        models = os.listdir(RESDIRPATH_MODS)
        models.remove("logs")

        weighting_params = {"MIN_RV":0.5,
                            "VEL_LINSPACE":"-300,300,601",
                            "ERR_WEIGHT":1,
                            "ANTI_SNR":1,
                            "SHOW":0}

        if len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) > 0:
            c = len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) - 1 #(substract "weights")
        else:
            c = 0

        for data in datadirs:
            for mod in models:
                count = len(datadirs)*len(models)
    
                # Get one file to input into --f with os.listdir
                all_obs = os.listdir(RESDIRPATH_PREPROC+data)
                for i in all_obs:
                    if i.endswith(".csv"):
                        datafile = i
                        break
                    
                # Loop over the parameters by looping into the array
                logfilename = "weighting-"+str(c)               # Name of the log file for this set of parameters
                str_var = str(c)

                os.makedirs(RESDIRPATH_WEIGHT+"logs/", exist_ok=True)
                path_to_log = RESDIRPATH_WEIGHT+"logs/"+logfilename+".txt"       # Where the logfile will be saved

                with open(RESDIRPATH_WEIGHT+"all_SNR.txt", "a") as SNR_FILE:
                    SNR_FILE.write("interp ")
                    for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                        SNR_FILE.write(f"{dat} ")
                    for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                        SNR_FILE.write(f"{m} ")
                    for par in weighting_params.keys():
                        SNR_FILE.write(f"{weighting_params[par]} ")

                
                with open(RESDIRPATH_WEIGHT+"run_parameters.txt", 'a') as store_params:
                    store_params.write(f"{c} ")
                    for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                        store_params.write(f"{dat} ")
                    for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                        store_params.write(f"{m} ")
                    for par in weighting_params.keys():
                        store_params.write(f"{weighting_params[par]} ")
                    store_params.write("\n")
                    

                with open(RESDIRPATH_WEIGHT+"obs_cut.txt", "a") as file:
                    file.write(f"{c}\n")

                # Call the cmd line for this set of parameters
                cmd = [sys.executable, "-u", "code/Python_Script/scripts/weighted_ccf.py", 
                                    "--f", f"{RESDIRPATH_PREPROC+data+"/"+datafile}", 
                                    "--model", f"{RESDIRPATH_MODS+mod}",
                                    "--save_f", f"{RESDIRPATH_WEIGHT}ccfs/{str_var}",
                                    "--min_rv", f"{weighting_params["MIN_RV"]}",
                                    f"--vel_linspace={weighting_params["VEL_LINSPACE"]}",
                                    "--err_weight", f"{weighting_params["ERR_WEIGHT"]}",
                                    "--anti_SNR", f"{weighting_params["ANTI_SNR"]}",
                                    "--show", f"{weighting_params["SHOW"]}"]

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
                
                c+=1
                plotting(RESDIRPATH_WEIGHT+"plots/", RESDIRPATH_INTERP+"plots/", RESDIRPATH_WEIGHT, RESDIRPATH_WEIGHT)
                print(f"Done {c}/{count} weightings")

        nb_iter += 1

        os.makedirs(RESDIRPATH_INTERP+"run_models", exist_ok=True)
        for mod in models:
            try:
                shutil.move(RESDIRPATH_MODS+mod, RESDIRPATH_INTERP+"run_models/")
            except shutil.Error:
                os.remove(RESDIRPATH_MODS+mod)
    
    return best_Tint_from_SNR, best_kIR_from_SNR


def use_MCMC_for_RV_eps(best_Tint, best_kIR):
    """Creates a simple model with any known best fit parameters and without broadening, then
    computes a MCMC until a best fit is found for both the rotational velocity (rot) and limb
    darkening (eps). Takes best_Tint and best_kIR as variables, which are float values for the
    best fit Tint and kIR. Returns the best fit values for rot and eps."""

    # Get some info on the run
    PARAMFILE = open("code/GridandPlot/params.toml", "rb")
    PARAMS = tomllib.load(PARAMFILE)

    # Create the folder to save the results
    RESDIRPATH_INTERP = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/"
    RESDIRPATH_MCMC = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/mcmc/"
    os.makedirs(RESDIRPATH_MCMC, exist_ok=True)

    # Create the necessary model
    MOD_PARAMS = {"PLANET": "bet Pic c",
                    "WL_RANGE": "1900,5530",
                    "SPECIES": "H2O",
                    "VMR": "8e-3",
                    "T_INT": str(best_Tint),
                    "RADIUS": 1.2,
                    "LOG_G": 4.24,
                    "K_IR": str(best_kIR),
                    "EPSILON": 0.81,
                    "RV": 0,
                    "STARFILE": "data/bPic1AUSpec_extrawidecut.dat",
                    "SHOW": 0}

    if not fnmatch.filter(os.listdir(RESDIRPATH_MCMC), r"prt-flux*"):
            # Create log
        logfilename = "create_mod-unbroadened_mcmc_model"
        path_to_log = RESDIRPATH_MCMC+logfilename+".txt"       # Where the logfile will be saved
                    
            # Call the cmd line for this set of parameters
        cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                            "--f", RESDIRPATH_INTERP+"mcmc/",
                            "--planet", f"{MOD_PARAMS["PLANET"]}",
                            "--wl_range", f"{MOD_PARAMS["WL_RANGE"]}",
                            "--species", f"{MOD_PARAMS["SPECIES"]}",
                            "--vmr", f"{MOD_PARAMS['VMR']}",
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

    # Then set up the run
        # find the model
    MOD_NAME = (f"prt-flux_wl_{MOD_PARAMS["WL_RANGE"].split(",")[0]}nm,{MOD_PARAMS["WL_RANGE"].split(",")[1]}nm"
                f"-species_{MOD_PARAMS["SPECIES"]}"
                f"-vmr_{float(MOD_PARAMS["VMR"]):.2e}"
                f"-temp_{float(MOD_PARAMS["T_INT"]):.0f}K-"
                f"rad_{float(MOD_PARAMS["RADIUS"]):.2f}"
                f"-logg_{MOD_PARAMS["LOG_G"]}"
                f"-kIR_{float(MOD_PARAMS["K_IR"]):.1e}" + 
                (f"-rot_{MOD_PARAMS["RV"]}kms-_{MOD_PARAMS["EPSILON"]}" if MOD_PARAMS["RV"] > 0 else "") + 
                f"-planet_{MOD_PARAMS["PLANET"].replace(" ", "")}.csv")
    PATH_TO_MOD = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/mcmc/" + MOD_NAME

        # find the data
    all_files = os.listdir(f"results/{PARAMS["saving_info"]["resdirname"]}/interp/mcmc/")
    for file in all_files:
        if "postavg" in file and "anti" not in file and ".csv" in file:
                DATAFILE_PATH = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/mcmc/"+file
                break
    MCMC_PARAMS = {"MODEL": PATH_TO_MOD,
                   "DATA": DATAFILE_PATH,
                   "WALKERS": 40,
                   "NB_ITERS": 600,
                   "VEL_LINSPACE": "-150,150,341",
                   "INTERPOL": True}
    
        # Create a log file:
    LOG_FILE_NAME = "log_mcmc.txt"
    
    cmd = [sys.executable, "-u", "code/Python_Script/scripts/run_mcmc.py",
           "--model", f"{MCMC_PARAMS["MODEL"]}",
           "--f", f"{MCMC_PARAMS["DATA"]}",
           "--n_walkers", f"{MCMC_PARAMS["WALKERS"]}",
           "--n_iter", f"{MCMC_PARAMS["NB_ITERS"]}",
           f"--vel_linspace={MCMC_PARAMS["VEL_LINSPACE"]}",
           "--interpol", f"{MCMC_PARAMS["INTERPOL"]}"]

        # And run the process, saving stdout to our log file
    ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
    with open(RESDIRPATH_MCMC+LOG_FILE_NAME, "w") as f:
        temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in temp.stdout:
            f.write(ansi_escape.sub("", line))
            print(line)
        stp = temp.wait()
        if stp != 0:
            print("mcmc error")
            exit()

    #come back later, need to exit with RV and eps
    

# Use the iteration to check the MCMC results
def check_best_paramset_rot_rad(best_Tint, best_kIR, best_RV, best_eps):
    """Verifies the MCMC results by running a few best fit and find the best fit radius. Takes
    best fit values for best_Tint, best_kIR, best_RV and best_eps, then re-run a few models around
    these values until a best fit parameter is found. Returns the best fit values for rot and the 
    radius."""

    #Loading the interpolation parameters
    PARAMFILE = open("code/GridandPlot/params.toml", "rb")
    PARAMS = tomllib.load(PARAMFILE)

    RESDIRPATH_INTERP = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/"
    RESDIRPATH_WEIGHT = RESDIRPATH_INTERP + "new_weightings/"

    os.makedirs(RESDIRPATH_INTERP+"plots/", exist_ok=True)
    os.makedirs(RESDIRPATH_INTERP+"best_fit_plots/", exist_ok=True)

    if "best_fits_rv_radius.txt" not in os.listdir(RESDIRPATH_INTERP):
        with open(RESDIRPATH_INTERP+"best_fits_rv_radius.txt", "w") as file:
            file.write("RV radius best_diff predicted_SNR\n")

    #Initialise the loop
    tolrv = 20
    tolrad = 5
    nb_iter = 0
    while tolrv > 0.1 and tolrad > 0.1 or nb_iter < 2:
        with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
            log.write(f"Starting iteration for RV and radius number {nb_iter}\n")

        #Initialisation
            #Collect the new data
        data = pd.read_csv(RESDIRPATH_WEIGHT+"all_SNR.txt", sep=" ")
        reduced_frame = pd.DataFrame()
        reduced_frame["RV"] = data["rot"]
        reduced_frame["radius"] = data["radius"]
        reduced_frame["anti_CCF_SNR"] = data["anti_CCF_SNR"]
        reduced_frame["CCF_SNR"] = data["CCF_SNR"]

        #Then get the different RVs and radius values
            # Get anti_CCF_SNR and CCF_SNR means for each pairs of values
        grouped_data_RV_rad = reduced_frame.groupby(["RV", "radius"])        # Group the SNR and anti_SNR by values of Tint and kIR
        RV_rad_values = list(zip(*grouped_data_RV_rad.groups.keys()))       # Get the "keys", which are the values of k_IR and Tint

                # Make a new frame with those values 
        aveframe_RV_rad = pd.DataFrame({"T_int":RV_rad_values[0], "k_IR":RV_rad_values[1]})   
        aveframe_RV_rad["anti_CCF_SNR"] = list(grouped_data_RV_rad["anti_CCF_SNR"].mean())
        aveframe_RV_rad["CCF_SNR"] = list(grouped_data_RV_rad["CCF_SNR"].mean())

            #Then the RV contain letters, so pass them all through a regex string to get the actual values
        aveframe_RV_rad["RV"] = [float(re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", val)[0]) for val in aveframe_RV_rad["RV"]]

            #And weight the data with the difference between SNR and anti SNR to counteract the effects of the telluric lines
        SNR_diff = abs(aveframe_RV_rad["CCF_SNR"] - aveframe_RV_rad["anti_CCF_SNR"])
        SNR_weights = [(diff - min(SNR_diff))/(max(SNR_diff) - min(SNR_diff)) for diff in SNR_diff]
        aveframe_RV_rad["weighted_SNR"] = aveframe_RV_rad["CCF_SNR"]*SNR_weights
        aveframe_RV_rad["weighted_anti_SNR"] = aveframe_RV_rad["anti_CCF_SNR"]*SNR_weights
        print(SNR_weights)

        # Fit a polynomial to the data
        POLY_FIRST_GUESS_SNR = (2,2,2,2,2,2,2,2,2) #guess that RV=20km/s, radius=1.2M_J and the std deviation are 5km/s and 0.2M_J 
        POLY_FIRST_GUESS_ANTI = (1,1,1,1,1,1,1,1,1)
        
        best_fit_SNR, SNR_cov = sp.optimize.curve_fit(D2_2order_poly, (np.array(aveframe_RV_rad["RV"]), np.array(aveframe_RV_rad["radius"])), np.array(aveframe_RV_rad["weighted_SNR"]), POLY_FIRST_GUESS_SNR, maxfev=50000)
        best_fit_anti_SNR, anti_SNR_cov = sp.optimize.curve_fit(D2_2order_poly, (np.array(aveframe_RV_rad["RV"]), np.array(aveframe_RV_rad["radius"])), np.array(aveframe_RV_rad["weighted_anti_SNR"]), POLY_FIRST_GUESS_ANTI, maxfev=500000)

        lst_RV = np.linspace(min(aveframe_RV_rad["RV"]), max(aveframe_RV_rad["radius"]), 100)
        lst_radii = np.linspace(min(aveframe_RV_rad["radius"]), max(aveframe_RV_rad["radius"]), 100)
        RVs,radii = np.meshgrid(lst_RV,lst_radii)
        SNR_fitted_poly = D2_2order_poly((RVs, radii), *best_fit_SNR).reshape(len(RVs), len(radii))
        anti_SNR_fitted_poly = D2_2order_poly((RVs, radii), *best_fit_anti_SNR).reshape(len(RVs), len(radii))

            #Get the maximums from the fit
        ind_best_SNR = [np.argmax(SNR_fitted_poly)//len(RVs), np.argmax(SNR_fitted_poly)%len(RVs)]
        ind_anti_best_SNR = [np.argmax(anti_SNR_fitted_poly)//len(RVs), np.argmax(anti_SNR_fitted_poly)%len(RVs)]
        best_SNR = SNR_fitted_poly[ind_best_SNR[0]][ind_best_SNR[1]]
        best_diff = np.max(abs(SNR_fitted_poly - anti_SNR_fitted_poly))   #this is to test that there is actually a signal
        best_RV_from_SNR = RVs[ind_best_SNR[0]][ind_best_SNR[1]]
        best_rad_from_SNR = radii[ind_best_SNR[0]][ind_best_SNR[1]]

            # Check that there actual is a signal and log it
        if best_diff < 4:
            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write(f"There is no clear signal for RV and rad, maximum difference between SNR and anti-SNR : {best_diff}\n")

        with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
            log.write(f"{nb_iter}: best RV is {best_RV_from_SNR}, best radius is {best_rad_from_SNR} "
                            f"and the predicted SNR is {best_SNR}\n")
            log.write(f"Starting model run.\n")

        with open(RESDIRPATH_INTERP+"best_fits_rv_radius.txt", "a") as file:
            file.write(f"{best_RV_from_SNR} {best_rad_from_SNR} {best_diff} {best_SNR} {SNR_cov} {anti_SNR_cov}\n")

        # Plot this to keep a trace of it:
        fig, (ax1, ax2) = plt.subplots(2,1)

        ax1.grid(alpha=0.3)
        ax2.grid(alpha=0.3)

        ax1.scatter(aveframe_RV_rad["RV"], aveframe_RV_rad["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")
        ax2.scatter(aveframe_RV_rad["radius"], aveframe_RV_rad["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")

        ax1.scatter(aveframe_RV_rad["RV"], aveframe_RV_rad["anti_CCF_SNR"], color="darkred", marker=".", s=3, label="anti SNR")
        ax2.scatter(aveframe_RV_rad["radius"], aveframe_RV_rad["anti_CCF_SNR"], color="darkred", marker=".", s=3, label="anti SNR")

        ax1.plot(lst_RV, SNR_fitted_poly[ind_best_SNR[0]][:], color="green", label="poly fit SNR")
        ax2.plot(lst_radii, SNR_fitted_poly[:][ind_best_SNR[1]], color="green", label="poly fit SNR")

        ax1.plot(lst_RV, anti_SNR_fitted_poly[ind_anti_best_SNR[0]][:], color="red", label="poly fit anti SNR")
        ax2.plot(lst_radii, anti_SNR_fitted_poly[:][ind_best_SNR[1]], color="red", label="poly fit anti SNR")

        ax1.scatter(aveframe_RV_rad["RV"], aveframe_RV_rad["weighted_SNR"], color="green", marker="+", linewidth=1, label="weighted SNR")
        ax2.scatter(aveframe_RV_rad["radius"], aveframe_RV_rad["weighted_SNR"], color="green", marker="+", linewidth=1, label="weighted SNR")

        ax1.scatter(aveframe_RV_rad["RV"], aveframe_RV_rad["weighted_anti_SNR"], color="red", marker="+", linewidth=1, label="weighted anti SNR")
        ax2.scatter(aveframe_RV_rad["radius"], aveframe_RV_rad["weighted_anti_SNR"], color="red", marker="+", linewidth=1, label="weighted anti SNR")

        ax1.set_xlabel("Radial velocity (km/s)")
        ax2.set_xlabel(r"Radius ($M_J$)")
        ax1.set_ylabel("SNR")
        ax2.set_ylabel("SNR")

        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        fig.savefig(f"{RESDIRPATH_INTERP}best_fit_plots/RV_radius_iter{nb_iter}.pdf", dpi=300, bbox_inches="tight")
        plt.close()

        #Then run the new models
        tolrv = abs(aveframe_RV_rad["RV"][np.argmax(aveframe_RV_rad["CCF_SNR"])] - best_RV_from_SNR)
        tolrad = abs(aveframe_RV_rad["radius"][np.argmax(aveframe_RV_rad["CCF_SNR"])] - best_rad_from_SNR)
        
        if tolrv == 0:
            tolrv = 2
        if tolrad == 0:
            tolrad = 0.3
        
            # New parameters to run with
        newrvs = [best_RV_from_SNR - 1.25*tolrv, best_RV, best_RV_from_SNR, best_RV_from_SNR + 1.25*tolrv]
        newrads = [best_rad_from_SNR - 1.25*tolrad, best_rad_from_SNR, best_rad_from_SNR + 1.25*tolrad]
        
            #We do not want to include impossible values
        if newrvs[0] <= 0:
            newrvs[0] = 0

        if newrads[0] <= 0:
            newrads[0] = 0

        lst_rvs_rads = list(it.product(newrvs, newrads))


            # Other parameters
        other_params = {"PLANET": "bet Pic c",
                        "WL_RANGE": "1900,5530",
                        "T_INT": str(best_Tint),
                        "SPECIES": "H2O,CO",
                        "VMR": "5e-2,5e-2",
                        "K_IR": str(best_kIR),
                        "LOG_G": 4.24,
                        "EPSILON": best_eps,
                        "STARFILE": "data/bPic1AUSpec_extrawidecut.dat",
                        "SHOW": 0}

            #Initialisation
        nb = len(newrvs) * len(newrads)
        count = 0
        for params_set in lst_rvs_rads:
            # Create log
            logfilename = "create_mod-RVs_"+str(params_set[0])+"-radii"+str(params_set[1])+"-"
            for key in list(other_params.keys())[:8]:
                logfilename = logfilename+"-"+key+"_"+str(other_params[key])

            path_to_alllog = RESDIRPATH_INTERP+"new_models/logs/"
            os.makedirs(path_to_alllog, exist_ok=True)
            path_to_log = path_to_alllog+logfilename+".txt"       # Where the logfile will be saved
            
            # Call the cmd line for this set of parameters
            cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                                "--f", RESDIRPATH_INTERP+"new_models/",
                                "--planet", f"{other_params["PLANET"]}",
                                "--wl_range", f"{other_params["WL_RANGE"]}",
                                "--species", f"{other_params["SPECIES"]}",
                                "--vmr", f"{other_params['VMR']}",
                                "--T_int", f"{other_params['T_INT']}",
                                "--radius", f"{params_set[1]}",
                                "--log_g", f"{other_params["LOG_G"]}",
                                "--k_IR", f"{other_params['K_IR']}",
                                "--rot", f"{params_set[0]}",
                                "--epsilon", f"{other_params["EPSILON"]}",
                                "--star_file", f"{other_params["STARFILE"]}",
                                "--show", f"{other_params["SHOW"]}"]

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
            count+=1
            print(f"Model {count}/{nb} done.")


        with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
            log.write("Starting weighting run.\n")

        #Once they are all done running
        #Run against the data using weighting
        RESDIRPATH_WEIGHT = RESDIRPATH_INTERP+"new_weightings/"
        os.makedirs(RESDIRPATH_WEIGHT, exist_ok=True)
        os.makedirs(RESDIRPATH_WEIGHT+"ccfs", exist_ok=True)

        RESDIRPATH_PREPROC = f"results/{PARAMS["saving_info"]["resdirname"]}/preprocess/"
        RESDIRPATH_MODS = RESDIRPATH_INTERP+"new_models/"
    
        datadirs = os.listdir(RESDIRPATH_PREPROC)
        datadirs.remove("logs")
        models = os.listdir(RESDIRPATH_MODS)
        models.remove("logs")

        weighting_params = {"MIN_RV":0.5,
                            "VEL_LINSPACE":"-300,300,601",
                            "ERR_WEIGHT":1,
                            "ANTI_SNR":1,
                            "SHOW":0}

        if len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) > 0:
            c = len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) - 1 #(substract "weights")
        else:
            c = 0

        for data in datadirs:
            for mod in models:
                count = len(datadirs)*len(models)
    
                # Get one file to input into --f with os.listdir
                all_obs = os.listdir(RESDIRPATH_PREPROC+data)
                for i in all_obs:
                    if i.endswith(".csv"):
                        datafile = i
                        break
                    
                # Loop over the parameters by looping into the array
                logfilename = "weighting-"+str(c)               # Name of the log file for this set of parameters
                str_var = str(c)

                os.makedirs(RESDIRPATH_WEIGHT+"logs/", exist_ok=True)
                path_to_log = RESDIRPATH_WEIGHT+"logs/"+logfilename+".txt"       # Where the logfile will be saved

                with open(RESDIRPATH_WEIGHT+"all_SNR.txt", "a") as SNR_FILE:
                    SNR_FILE.write("interp")
                    for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                        SNR_FILE.write(f"{dat} ")
                    for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                        SNR_FILE.write(f"{m} ")
                    for par in weighting_params.keys():
                        SNR_FILE.write(f"{weighting_params[par]} ")

                
                with open(RESDIRPATH_WEIGHT+"run_parameters.txt", 'a') as store_params:
                    store_params.write(f"{c} ")
                    for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                        store_params.write(f"{dat} ")
                    for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                        store_params.write(f"{m} ")
                    for par in weighting_params.keys():
                        store_params.write(f"{weighting_params[par]} ")
                    store_params.write("\n")
                    

                with open(RESDIRPATH_WEIGHT+"obs_cut.txt", "a") as file:
                    file.write(f"{c}\n")

                # Call the cmd line for this set of parameters
                cmd = [sys.executable, "-u", "code/Python_Script/scripts/weighted_ccf.py", 
                                    "--f", f"{RESDIRPATH_PREPROC+data+"/"+datafile}", 
                                    "--model", f"{RESDIRPATH_MODS+mod}",
                                    "--save_f", f"{RESDIRPATH_WEIGHT}ccfs/{str_var}",
                                    "--min_rv", f"{weighting_params["MIN_RV"]}",
                                    f"--vel_linspace={weighting_params["VEL_LINSPACE"]}",
                                    "--err_weight", f"{weighting_params["ERR_WEIGHT"]}",
                                    "--anti_SNR", f"{weighting_params["ANTI_SNR"]}",
                                    "--show", f"{weighting_params["SHOW"]}"]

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
                
                c+=1
                plotting(RESDIRPATH_WEIGHT+"plots/", RESDIRPATH_INTERP+"plots/", RESDIRPATH_WEIGHT, RESDIRPATH_WEIGHT)
                print(f"Done {c}/{count} weightings")

        nb_iter += 1
        os.makedirs(RESDIRPATH_INTERP+"run_models", exist_ok=True)
        for mod in models:
            shutil.move(RESDIRPATH_MODS+mod, RESDIRPATH_INTERP+"run_models/"+mod)
    return best_RV_from_SNR, best_rad_from_SNR

def get_best_vmr(best_Tint, best_kIR, best_RV, best_rad, best_eps):
    """Find best fit values for the volume mixing ratio (vmr) of molecules for which models have
    already been run. Find a best fit vmr and re-runs models around that vmr until the difference
    between successive best fits is small enough. Takes best fit values for Tint, kIR, rot, the 
    radius and epsilon."""

    #Loading the interpolation parameters
    PARAMFILE = open("code/GridandPlot/params.toml", "rb")
    PARAMS = tomllib.load(PARAMFILE)

    RESDIRPATH_INTERP = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/"
    os.makedirs(RESDIRPATH_INTERP+"plots/", exist_ok=True)
    os.makedirs(RESDIRPATH_INTERP+"best_fit_plots/", exist_ok=True)


   #Initialisation
        #Collect the new data
    data = pd.read_csv(RESDIRPATH_INTERP+"new_weightings/all_SNR.txt", sep=" ")
    species = set(data["species"])

    lst_bst_vmrs = []
    for spec in species:
        if f"best_fits_vmr_{spec}.txt" not in os.listdir(RESDIRPATH_INTERP):
            with open(RESDIRPATH_INTERP+f"best_fits_vmr_{spec}.txt", "w") as file:
                file.write("VMR best_diff predicted_SNR\n")

        tolvmr = 1
        nb_iter = 0 
        while tolvmr > 0.5e-4 or nb_iter < 10:
            #Start the log:
            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write(f"Starting iteration for {spec} and vmr {nb_iter}\n")

            # Get the data
            data = pd.read_csv(RESDIRPATH_INTERP+"new_weightings/all_SNR.txt", sep=" ") #We need to redo this inside the loop

                #But only the parts we want
            mask = data["species"] = spec
            reduced_frame = pd.DataFrame()
            reduced_frame["species"] = data[mask]["species"]
            reduced_frame["vmr"] = data[mask]["vmr"]
            reduced_frame["anti_CCF_SNR"] = data[mask]["anti_CCF_SNR"]
            reduced_frame["CCF_SNR"] = data[mask]["CCF_SNR"]

                # Then get a list of all the possible vmrs for this species
                    # Get anti_CCF_SNR and CCF_SNR means for each values
            grouped_data_species_vmr = reduced_frame.groupby(["vmr"])        # Group the SNR and anti_SNR by vmr
            species_vmr_values = list(zip(*grouped_data_species_vmr.groups.keys()))       # Get the "keys", which are the vmrs

                # Make a new frame with those values 
            aveframe_species_vmr = pd.DataFrame({"vmr":species_vmr_values[1]})   
            aveframe_species_vmr["anti_CCF_SNR"] = list(grouped_data_species_vmr["anti_CCF_SNR"].mean())
            aveframe_species_vmr["CCF_SNR"] = list(grouped_data_species_vmr
                                                   ["CCF_SNR"].mean())

                #And weight the data with the difference between SNR and anti SNR to counteract the effects of the telluric lines
            SNR_diff = abs(aveframe_species_vmr["CCF_SNR"] - aveframe_species_vmr["anti_CCF_SNR"])
            SNR_weights = [(diff - min(SNR_diff))/(max(SNR_diff) - min(SNR_diff)) for diff in SNR_diff]
            aveframe_species_vmr["weighted_SNR"] = aveframe_species_vmr["CCF_SNR"]*SNR_weights
            aveframe_species_vmr["weighted_anti_SNR"] = aveframe_species_vmr["anti_CCF_SNR"]*SNR_weights

            # Now we can start fitting:
            POLY_FIRST_GUESS_SNR = (1e-3, 1e-3, 1e-3, 1e-3, None, None, None, None, None) 
            POLY_FIRST_GUESS_ANTI = (1e-4, 1e-4, 1e-4, 1e-3, None, None, None, None, None) #None are because poly func is made for 2D parametrisation
        
            best_fit_SNR, SNR_cov = sp.optimize.curve_fit(D2_2order_poly, np.array(aveframe_species_vmr["vmr"]), 
                                                          np.array(aveframe_species_vmr["weighted_SNR"]), POLY_FIRST_GUESS_SNR, 
                                                          maxfev=50000)
            best_fit_anti_SNR, anti_SNR_cov = sp.optimize.curve_fit(D2_2order_poly, np.array(aveframe_species_vmr["vmr"]), 
                                                        np.array(aveframe_species_vmr["weighted_SNR"]), POLY_FIRST_GUESS_ANTI, 
                                                        maxfev=500000)

            lst_vmrs = np.linspace(min(aveframe_species_vmr["vmr"]), max(aveframe_species_vmr["vmr"]), 100)
            SNR_fitted_poly = D2_2order_poly(lst_vmrs, *best_fit_SNR)
            anti_SNR_fitted_poly = D2_2order_poly(lst_vmrs, *best_fit_anti_SNR)

                #Get the maximums from the fit
            ind_best_SNR = np.argmax(SNR_fitted_poly)
            ind_anti_best_SNR = np.argmax(anti_SNR_fitted_poly)
            best_SNR = SNR_fitted_poly[ind_best_SNR]
            best_diff = np.max(abs(SNR_fitted_poly - anti_SNR_fitted_poly))   #this is to test that there is actually a signal
            best_vmr_from_SNR = lst_vmrs[ind_best_SNR]

                # Check that there actual is a signal and log it
            if best_diff < 4:
                with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                    log.write(f"There is no clear signal for the vmr of {spec}, maximum difference between SNR and anti-SNR :"
                              f" {best_diff}\n")

            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write(f"{nb_iter}: best vmr for {spec} is {best_vmr_from_SNR}, "
                            f"and the predicted SNR is {best_SNR}\n")
                log.write(f"Starting model run.\n")

            with open(RESDIRPATH_INTERP+f"best_fits_vmr_{spec}.txt", "a") as file:
                file.write(f"{best_vmr_from_SNR} {best_diff} {best_SNR} {SNR_cov} {anti_SNR_cov}\n")

                    # Plot this to keep a trace of it:
            fig, ax1 = plt.subplots(1,1)

            ax1.grid(alpha=0.3)

            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")
            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["anti_CCF_SNR"], color="darkred", marker=".", s=3, 
                        label="anti SNR")

            ax1.plot(lst_vmrs, SNR_fitted_poly[ind_best_SNR], color="green", label="poly fit SNR")
            ax1.plot(lst_vmrs, anti_SNR_fitted_poly[ind_anti_best_SNR], color="red", label="poly fit anti SNR")

            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["weighted_SNR"], color="green", marker="+", linewidth=1, 
                        label="weighted SNR")
            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["weighted_anti_SNR"], color="red", marker="+", linewidth=1, 
                        label="weighted anti SNR")

            ax1.set_xlabel(r"VMR ($kg/m^3$)")
            ax1.set_ylabel("SNR")

            ax1.set_xscale("log")

            ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

            fig.savefig(f"{RESDIRPATH_INTERP}best_fit_plots/{spec}_vmr_iter{nb_iter}.pdf", dpi=300, bbox_inches="tight")
            plt.close()


            #Then run the new models
            tolvmr = abs(aveframe_species_vmr["vmr"][np.argmax(aveframe_species_vmr["CCF_SNR"])] - best_vmr_from_SNR)
            if tolvmr == 0:
                tolvmr = 0.5
        
                # New parameters to run with
            newvmrs = [best_vmr_from_SNR - 1.25*tolvmr, best_vmr_from_SNR, best_vmr_from_SNR + 1.25*tolvmr]

            if newvmrs[0] <= 0:
                newvmrs[0] = 0

                # Other parameters
            other_params = {"PLANET": "bet Pic c",
                "WL_RANGE": "1900,5530",
                "T_INT": str(best_Tint),
                "RADIUS": str(best_rad),
                "SPECIES": str(spec),
                "K_IR": str(best_kIR),
                "RV": str(best_RV),
                "LOG_G": 4.24,
                "EPSILON": str(best_eps),
                "STARFILE": "data/bPic1AUSpec_extrawidecut.dat",
                "SHOW": 0}

                #Initialisation
            nb = len(newvmrs)
            count = 0
            for vmr in newvmrs:
                    # Create log
                logfilename = "create_mod-vmr_"+str(vmr)+"-"
                for key in list(other_params.keys())[:8]:
                    logfilename = logfilename+"-"+key+"_"+str(other_params[key])

                path_to_alllog = RESDIRPATH_INTERP+"new_models/logs/"
                os.makedirs(path_to_alllog, exist_ok=True)
                path_to_log = path_to_alllog+logfilename+".txt"       # Where the logfile will be saved

                        # Call the cmd line for this set of parameters
                cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                                    "--f", RESDIRPATH_INTERP+"new_models/",
                                    "--planet", f"{other_params["PLANET"]}",
                                    "--wl_range", f"{other_params["WL_RANGE"]}",
                                    "--species", f"{other_params["SPECIES"]}",
                                    "--vmr", f"{vmr}",
                                    "--T_int", f"{other_params['T_INT']}",
                                    "--radius", f"{other_params["RADIUS"]}",
                                    "--log_g", f"{other_params["LOG_G"]}",
                                    "--k_IR", f"{other_params['K_IR']}",
                                    "--rot", f"{other_params["RV"]}",
                                    "--epsilon", f"{other_params["EPSILON"]}",
                                    "--star_file", f"{other_params["STARFILE"]}",
                                    "--show", f"{other_params["SHOW"]}"]
                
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
                count+=1
                print(f"Model {count}/{nb} done.")

            #Once this is done, start the weighting run
            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write("Starting weighting run.\n")

            RESDIRPATH_WEIGHT = RESDIRPATH_INTERP+"new_weightings/"
            os.makedirs(RESDIRPATH_WEIGHT, exist_ok=True)
            os.makedirs(RESDIRPATH_WEIGHT+"ccfs", exist_ok=True)

            RESDIRPATH_PREPROC = f"results/{PARAMS["saving_info"]["resdirname"]}/preprocess/"
            RESDIRPATH_MODS = RESDIRPATH_INTERP+"new_models/"
    
            datadirs = os.listdir(RESDIRPATH_PREPROC)
            datadirs.remove("logs")
            models = os.listdir(RESDIRPATH_MODS)
            models.remove("logs")

            weighting_params = {"MIN_RV":0.5,
                    "VEL_LINSPACE":"-300,300,601",
                    "ERR_WEIGHT":1,
                    "ANTI_SNR":1,
                    "SHOW":0}
            
            if len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) > 0:
                c = len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) - 1 #(substract "weights")
            else:
                c = 0
                
            for data in datadirs:
                for mod in models:
                    count = len(datadirs)*len(models)
        
                    # Get one file to input into --f with os.listdir
                    all_obs = os.listdir(RESDIRPATH_PREPROC+data)
                    for i in all_obs:
                        if i.endswith(".csv"):
                            datafile = i
                            break
                        
                    # Loop over the parameters by looping into the array
                    logfilename = "weighting-"+str(c)               # Name of the log file for this set of parameters
                    str_var = str(c)
    
                    os.makedirs(RESDIRPATH_WEIGHT+"logs/", exist_ok=True)
                    path_to_log = RESDIRPATH_WEIGHT+"logs/"+logfilename+".txt"       # Where the logfile will be saved
    
                    with open(RESDIRPATH_WEIGHT+"all_SNR.txt", "a") as SNR_FILE:
                        SNR_FILE.write("interp")
                        for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                            SNR_FILE.write(f"{dat} ")
                        for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                            SNR_FILE.write(f"{m} ")
                        for par in weighting_params.keys():
                            SNR_FILE.write(f"{weighting_params[par]} ")
    
                    
                    with open(RESDIRPATH_WEIGHT+"run_parameters.txt", 'a') as store_params:
                        store_params.write(f"{c} ")
                        for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                            store_params.write(f"{dat} ")
                        for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                            store_params.write(f"{m} ")
                        for par in weighting_params.keys():
                            store_params.write(f"{weighting_params[par]} ")
                        store_params.write("\n")
                        
    
                    with open(RESDIRPATH_WEIGHT+"obs_cut.txt", "a") as file:
                        file.write(f"{c}\n")
    
                    # Call the cmd line for this set of parameters
                    cmd = [sys.executable, "-u", "code/Python_Script/scripts/weighted_ccf.py", 
                                        "--f", f"{RESDIRPATH_PREPROC+data+"/"+datafile}", 
                                        "--model", f"{RESDIRPATH_MODS+mod}",
                                        "--save_f", f"{RESDIRPATH_WEIGHT}ccfs/{str_var}",
                                        "--min_rv", f"{weighting_params["MIN_RV"]}",
                                        f"--vel_linspace={weighting_params["VEL_LINSPACE"]}",
                                        "--err_weight", f"{weighting_params["ERR_WEIGHT"]}",
                                        "--anti_SNR", f"{weighting_params["ANTI_SNR"]}",
                                        "--show", f"{weighting_params["SHOW"]}"]
    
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
                    
                    c+=1
                    plotting(RESDIRPATH_WEIGHT+"plots/", RESDIRPATH_INTERP+"plots/", RESDIRPATH_WEIGHT, RESDIRPATH_WEIGHT)
                    print(f"Done {c}/{count} weightings")
    
            nb_iter += 1
            os.makedirs(RESDIRPATH_INTERP+"run_models", exist_ok=True)
            for mod in models:
                shutil.move(RESDIRPATH_MODS+mod, RESDIRPATH_INTERP+"run_models/"+mod)
        lst_bst_vmrs.append((spec, best_vmr_from_SNR))
    return lst_bst_vmrs

def get_other_vmrs(lst_species, best_Tint, best_kIR, best_RV, best_rad, best_vmrs, best_eps):
    """Find best fitting values for a list of species for which no models have been run. Takes
    best fit values for Tint, kIR, rot, radius, pre-run vmrs and epsilon and find a best fit, 
    then successively re-run models around that best fit until the difference between successive
    fits is small enough. Also takes a list of species lst_species as input, which is the list of
    species to test this for."""
    #Loading the interpolation parameters
    PARAMFILE = open("code/GridandPlot/params.toml", "rb")
    PARAMS = tomllib.load(PARAMFILE)

    RESDIRPATH_INTERP = f"results/{PARAMS["saving_info"]["resdirname"]}/interp/"
    os.makedirs(RESDIRPATH_INTERP+"plots/", exist_ok=True)
    os.makedirs(RESDIRPATH_INTERP+"best_fit_plots/", exist_ok=True)

   #Initialisation
        #Collect the data
    data = pd.read_csv(RESDIRPATH_INTERP+"new_weightings/all_SNR.txt", sep=" ")
    species = set(data["species"])

        #Then we don't want to re-run this for something we've already run it for
    for spec in species:
        if spec in lst_species:
            lst_species.remove(spec)

    vmr_est = [1e-1, 1e-5, 1e-8]    # first estimation
    for spec in lst_species:
        tolvmr = 1
        nb_iter = 0 
        while tolvmr > 0.5e-4 or nb_iter < 10:
            #Start the log:
            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write(f"Starting iteration for {spec} and vmr {nb_iter}\n")

            #Run models first, as we have no data for this species yet
                # Model count
            nb = len(vmr_est)
            count = 0
            for vmr in vmr_est:
                # Initialisation
                    # Other parameters
                other_params = {"PLANET": "bet Pic c",
                    "WL_RANGE": "1900,5530",
                    "T_INT": str(best_Tint),
                    "RADIUS": str(best_rad),
                    "K_IR": str(best_kIR),
                    "RV": str(best_RV),
                    "LOG_G": 4.24,
                    "EPSILON": str(best_eps),
                    "STARFILE": "data/bPic1AUSpec_extrawidecut.dat",
                    "SHOW": 0}
                    
                    # Create log
                logfilename = "create_mod-vmr_"+str(vmr)+"-"
                for key in list(other_params.keys())[:8]:
                    logfilename = logfilename+"-"+key+"_"+str(other_params[key])

                path_to_alllog = RESDIRPATH_INTERP+"new_models/logs/"
                os.makedirs(path_to_alllog, exist_ok=True)
                path_to_log = path_to_alllog+logfilename+".txt"       # Where the logfile will be saved

                # Call the cmd line for this set of parameters
                cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                                        "--f", RESDIRPATH_INTERP+"new_models/",
                                        "--planet", f"{other_params["PLANET"]}",
                                        "--wl_range", f"{other_params["WL_RANGE"]}",
                                        "--species", f"{spec}",
                                        "--vmr", f"{vmr}",
                                        "--T_int", f"{other_params['T_INT']}",
                                        "--radius", f"{other_params["RADIUS"]}",
                                        "--log_g", f"{other_params["LOG_G"]}",
                                        "--k_IR", f"{other_params['K_IR']}",
                                        "--rot", f"{other_params["RV"]}",
                                        "--epsilon", f"{other_params["EPSILON"]}",
                                        "--star_file", f"{other_params["STARFILE"]}",
                                        "--show", f"{other_params["SHOW"]}"]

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
                count+=1
                print(f"Model {count}/{nb} done.")

            #Then the weighting
            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write("Starting weighting run.\n")

            RESDIRPATH_WEIGHT = RESDIRPATH_INTERP+"new_weightings/"
            os.makedirs(RESDIRPATH_WEIGHT, exist_ok=True)
            os.makedirs(RESDIRPATH_WEIGHT+"ccfs", exist_ok=True)

            RESDIRPATH_PREPROC = f"results/{PARAMS["saving_info"]["resdirname"]}/preprocess/"
            RESDIRPATH_MODS = RESDIRPATH_INTERP+"new_models/"

            datadirs = os.listdir(RESDIRPATH_PREPROC)
            datadirs.remove("logs")
            models = os.listdir(RESDIRPATH_MODS)
            models.remove("logs")

            weighting_params = {"MIN_RV":0.5,
            "VEL_LINSPACE":"-300,300,601",
            "ERR_WEIGHT":1,
            "ANTI_SNR":1,
            "SHOW":0}

            if len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) > 0:
                c = len(os.listdir(RESDIRPATH_WEIGHT+"ccfs/")) - 1 #(substract "weights")
            else:
                c = 0
                
            for data in datadirs:
                for mod in models:
                    count = len(datadirs)*len(models)
        
                    # Get one file to input into --f with os.listdir
                    all_obs = os.listdir(RESDIRPATH_PREPROC+data)
                    for i in all_obs:
                        if i.endswith(".csv"):
                            datafile = i
                            break
                        
                    # Loop over the parameters by looping into the array
                    logfilename = "weighting-"+str(c)               # Name of the log file for this set of parameters
                    str_var = str(c)

                    os.makedirs(RESDIRPATH_WEIGHT+"logs/", exist_ok=True)
                    path_to_log = RESDIRPATH_WEIGHT+"logs/"+logfilename+".txt"       # Where the logfile will be saved

                    with open(RESDIRPATH_WEIGHT+"all_SNR.txt", "a") as SNR_FILE:
                        SNR_FILE.write("interp")
                        for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                            SNR_FILE.write(f"{dat} ")
                        for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                            SNR_FILE.write(f"{m} ")
                        for par in weighting_params.keys():
                            SNR_FILE.write(f"{weighting_params[par]} ")

                    
                    with open(RESDIRPATH_WEIGHT+"run_parameters.txt", 'a') as store_params:
                        store_params.write(f"{c} ")
                        for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                            store_params.write(f"{dat} ")
                        for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                            store_params.write(f"{m} ")
                        for par in weighting_params.keys():
                            store_params.write(f"{weighting_params[par]} ")
                        store_params.write("\n")
                        

                    with open(RESDIRPATH_WEIGHT+"obs_cut.txt", "a") as file:
                        file.write(f"{c}\n")

                    # Call the cmd line for this set of parameters
                    cmd = [sys.executable, "-u", "code/Python_Script/scripts/weighted_ccf.py", 
                                        "--f", f"{RESDIRPATH_PREPROC+data+"/"+datafile}", 
                                        "--model", f"{RESDIRPATH_MODS+mod}",
                                        "--save_f", f"{RESDIRPATH_WEIGHT}ccfs/{str_var}",
                                        "--min_rv", f"{weighting_params["MIN_RV"]}",
                                        f"--vel_linspace={weighting_params["VEL_LINSPACE"]}",
                                        "--err_weight", f"{weighting_params["ERR_WEIGHT"]}",
                                        "--anti_SNR", f"{weighting_params["ANTI_SNR"]}",
                                        "--show", f"{weighting_params["SHOW"]}"]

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
                    
                    c+=1
                    plotting(RESDIRPATH_WEIGHT+"plots/", RESDIRPATH_INTERP+"plots/", RESDIRPATH_WEIGHT, RESDIRPATH_WEIGHT)
                    print(f"Done {c}/{count} weightings")



            os.makedirs(RESDIRPATH_INTERP+"run_models", exist_ok=True)
            for mod in models:
                shutil.move(RESDIRPATH_MODS+mod, RESDIRPATH_INTERP+"run_models/"+mod)
            
            # Now that we have a first estimate, we can do the fit and re-run this with a new estimate
                # Get the updated data
            data = pd.read_csv(RESDIRPATH_INTERP+"new_weightings/all_SNR.txt", sep=" ") #We need to redo this inside the loop

                #But only the lines that concern our species of interest
            mask = data["species"] = spec
            reduced_frame = pd.DataFrame()
            reduced_frame["species"] = data[mask]["species"]
            reduced_frame["vmr"] = data[mask]["vmr"]
            reduced_frame["anti_CCF_SNR"] = data[mask]["anti_CCF_SNR"]
            reduced_frame["CCF_SNR"] = data[mask]["CCF_SNR"]

                # Then get a list of all the possible vmrs for this species
                    # Get anti_CCF_SNR and CCF_SNR means for each values
            grouped_data_species_vmr = reduced_frame.groupby(["vmr"])        # Group the SNR and anti_SNR by vmr
            species_vmr_values = list(zip(*grouped_data_species_vmr.groups.keys()))       # Get the "keys", which are the vmr

                    # Make a new frame with those values 
            aveframe_species_vmr = pd.DataFrame({"vmr":species_vmr_values[1]})   
            aveframe_species_vmr["anti_CCF_SNR"] = list(grouped_data_species_vmr["anti_CCF_SNR"].mean())
            aveframe_species_vmr["CCF_SNR"] = list(grouped_data_species_vmr["CCF_SNR"].mean())

                    #And weight the data with the difference between SNR and anti SNR to counteract the effects of the telluric lines
            SNR_diff = abs(aveframe_species_vmr["CCF_SNR"] - aveframe_species_vmr["anti_CCF_SNR"])
            SNR_weights = [(diff - min(SNR_diff))/(max(SNR_diff) - min(SNR_diff)) for diff in SNR_diff]
            aveframe_species_vmr["weighted_SNR"] = aveframe_species_vmr["CCF_SNR"]*SNR_weights
            aveframe_species_vmr["weighted_anti_SNR"] = aveframe_species_vmr["anti_CCF_SNR"]*SNR_weights

            # Now we can start fitting:
            POLY_FIRST_GUESS_SNR = (1e-3, 1e-4, 1e-3, 1e-3, None, None, None, None, None)
            POLY_FIRST_GUESS_ANTI = (1e-3, 1e-4, 1e-3, 1e-3, None, None, None, None, None) #None are because poly func is made for 2D parametrisation

            best_fit_SNR, SNR_cov = sp.optimize.curve_fit(D2_2order_poly, np.array(aveframe_species_vmr["vmr"]), 
                                                          np.array(aveframe_species_vmr["weighted_SNR"]), POLY_FIRST_GUESS_SNR, 
                                                          maxfev=50000)
            best_fit_anti_SNR, anti_SNR_cov = sp.optimize.curve_fit(D2_2order_poly, np.array(aveframe_species_vmr["vmr"]), 
                                                        np.array(aveframe_species_vmr["weighted_SNR"]), POLY_FIRST_GUESS_ANTI, 
                                                        maxfev=500000)

            lst_vmrs = np.linspace(min(aveframe_species_vmr["vmr"]), max(aveframe_species_vmr["vmr"]), 100)
            SNR_fitted_poly = D2_2order_poly(lst_vmrs, *best_fit_SNR)
            anti_SNR_fitted_poly = D2_2order_poly(lst_vmrs, *best_fit_anti_SNR)

                #Get the maximums from the fit
            ind_best_SNR = np.argmax(SNR_fitted_poly)
            ind_anti_best_SNR = np.argmax(anti_SNR_fitted_poly)
            best_SNR = SNR_fitted_poly[ind_best_SNR]
            best_diff = np.max(abs(SNR_fitted_poly - anti_SNR_fitted_poly))   #this is to test that there is actually a signal
            best_vmr_from_SNR = lst_vmrs[ind_best_SNR]

                # Check that there actual is a signal and log it
            if best_diff < 4:
                with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                    log.write(f"There is no clear signal for the vmr of {spec}, maximum difference between SNR and anti-SNR : "
                              f"{best_diff}\n")

            with open(RESDIRPATH_INTERP+"log.txt", "a") as log:
                log.write(f"{nb_iter}: best vmr for {spec} is {best_vmr_from_SNR}, "
                            f"and the predicted SNR is {best_SNR}\n")
                log.write(f"Starting model run.\n")

            with open(RESDIRPATH_INTERP+f"best_fits_vmr_{spec}.txt", "a") as file:
                file.write(f"{best_vmr_from_SNR} {best_diff} {best_SNR} {SNR_cov} {anti_SNR_cov}\n")

                    # Plot this to keep a trace of it:
            fig, ax1 = plt.subplots(1,1)

            ax1.grid(alpha=0.3)

            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["CCF_SNR"], color="darkgreen", marker=".", s=3, label="SNR")
            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["anti_CCF_SNR"], color="darkred", marker=".", s=3, 
                        label="anti SNR")

            ax1.plot(lst_vmrs, SNR_fitted_poly[ind_best_SNR], color="green", label="poly fit SNR")
            ax1.plot(lst_vmrs, anti_SNR_fitted_poly[ind_anti_best_SNR], color="red", label="poly fit anti SNR")

            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["weighted_SNR"], color="green", marker="+", linewidth=1, 
                        label="weighted SNR")
            ax1.scatter(aveframe_species_vmr["vmr"], aveframe_species_vmr["weighted_anti_SNR"], color="red", marker="+", linewidth=1, 
                        label="weighted anti SNR")

            ax1.set_xlabel(r"VMR ($kg/m^3$)")
            ax1.set_ylabel("SNR")

            ax1.set_xscale("log")

            ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

            fig.savefig(f"{RESDIRPATH_INTERP}best_fit_plots/{spec}_vmr_iter{nb_iter}.pdf", dpi=300, bbox_inches="tight")
            plt.close()

            #Then run the new models
            tolvmr = abs(aveframe_species_vmr["vmr"][np.argmax(aveframe_species_vmr["CCF_SNR"])] - best_vmr_from_SNR)
            if tolvmr == 0:
                tolvmr = 0.5

                # New parameters to run with
            vmr_est = [best_vmr_from_SNR - 1.25*tolvmr, best_vmr_from_SNR, best_vmr_from_SNR + 1.25*tolvmr]

            if vmr_est[0] <= 0:
                vmr_est[0] = 0


def D2_2order_poly(M, a, b, c, d, e, f, g, h, j):
    """2D or 3D polynomial, with M (a 1D or 2D matrix) as input, along with parameters a, b, c, d
    e and f. Returns either "a*(x**2) + b*(y**2) + c*x*y + d*x + e*y + f" or "a*x**2 + b*x + c"."""
    try:
        x,y=M
        return a*(x**3) + b*(y**3) + c*(x**2)*(y**2) + d*(x**2) + e*(y**2) + f*x*y + g*x + h*y + j
    except:
        x=M
        return a*x**3 + b*x**2 + c*x + d


if __name__ == "__main__":
    # First get the best parameters
    #best_Tint, best_kIR = get_best_paramset_Tint_kIR()
    best_Tint = 768.6868686868687 
    best_kIR = 0.030303030303030304
    best_RV, best_eps = use_MCMC_for_RV_eps(best_Tint, best_kIR)
    best_RV_updated, best_rad = check_best_paramset_rot_rad(best_Tint, best_kIR, best_RV, best_eps)
    lst_species = ["H2O", "CO2", "CO", "CH4", "SiO", "NH3", "HCN", "C2H2", "H2S", "O3", "PH3"]
    bst_vmrs = get_best_vmr(lst_species, best_Tint, best_kIR, best_RV_updated, best_rad, best_eps)

    # Then we can plot all of this again, just to make sure we have good results
    PARAMFILE = open("code/GridandPlot/params.toml", "rb")
    PARAMS = tomllib.load(PARAMFILE)
    plotting(f"results/{PARAMS["saving_info"]["resdirname"]}/interp/new_weightings/"+"plots/", 
             f"results/{PARAMS["saving_info"]["resdirname"]}/interp/"+"plots/", 
             f"results/{PARAMS["saving_info"]["resdirname"]}/interp/new_weightings/", 
             f"results/{PARAMS["saving_info"]["resdirname"]}/interp/new_weightings/")