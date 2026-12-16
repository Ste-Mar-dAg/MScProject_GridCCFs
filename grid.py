import os
import sys
import shutil
import re
import tomllib
import subprocess
import numpy as np
import itertools as it
from plot import plotting
from pathlib import Path


# Before starting, modify the params.toml file to fit the grid you want to run
    #Loading the parameters
PARAMFILE = open("code/GridandPlot/params.toml", "rb")
PARAMS = tomllib.load(PARAMFILE)

# Running pre_process:
def run_preprocess(pre_process_params, resdirpath):
    """Run the pre_process code over given data, following the parameters given in the params file
    and looping over them if there are multiple, then store the results in the folder given by the
    parameter resdirname."""
 
    # Use itertool to make a list of all possible iterations
    PARAMS_ARRAY = list(it.product(*pre_process_params.values()))
    forfilename = list(pre_process_params.keys())[:4]
        
    # Loop over the parameters by looping into the array
    for param_set in PARAMS_ARRAY: 
        logfilename = "pre_process-"                # Name of the log file for this set of parameters
        str_var = "preproc"                    # List of variables as string to keep track of what is what in folders/files
        for ind, val in enumerate(param_set[:4]):
            logfilename = logfilename+"-"+forfilename[ind]+"_"+str(val)
            str_var = str_var+"-"+forfilename[ind]+"_"+str(val)

        os.makedirs(resdirpath+"logs/", exist_ok=True)
        os.makedirs(resdirpath+str_var, exist_ok=True)
        PATH_TO_LOG = resdirpath+"logs/"+logfilename+".txt"        # Where the logfile will be saved

        # Get the observations folder and copy them into the save folder so that everything is saved in
                #the right place
        SAVE_DIRS = os.listdir("data")
        SAVE_DIRS.remove(param_set[4].split("/")[-1])   #this removes the stellar spectra, but if there is a ZoneIdentifier, everything breaks
        for dir in SAVE_DIRS:
            os.makedirs(resdirpath+str_var+"/"+dir, exist_ok=True)

        # Call the cmd line for this set of parameters
            # The code saves the data to the --save_f option
        cmd = [sys.executable, "-u", "code/Python_Script/scripts/preprocess_data.py",
                                "--f", "data/",
                                "--save_f", f"{resdirpath+str_var}/",
                                "--std_treshold", f"{param_set[1]}",
                                "--peak_width", f"{param_set[2]}",
                                "--crop_nm", f"{param_set[3]}",
                                "--cut_telluric", f"{param_set[0]}",
                                "--star_folder", f"{param_set[4]}"]

        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
        with open(PATH_TO_LOG, "w") as f:
            temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in temp.stdout:
                f.write(ansi_escape.sub("", line))
    stp = temp.wait()
    if stp != 0:
        print("pre_process error")
        exit()

        
def run_mergeobs(merge_obs_params, resdirpath, preproc_dir):
    """Given a set of parameters given in the toml file, merge the observations according to 
    these parameters, taking the observations from the different directories the pre-processed 
    data is stored in, and stores the results in the same folders"""

    # Get a list of all the folders containing differently treated data:
    LST_DATADIRS = os.listdir(preproc_dir)
    LST_DATADIRS.remove("logs")

    # Use itertool to make a list of all possible iterations of the merging
    PARAMS_ARRAY = list(it.product(*merge_obs_params.values()))
    FORFILENAME = list(merge_obs_params.keys())

    for datadir in LST_DATADIRS:
        for param_set in PARAMS_ARRAY:
            logfilename = "merge_obs-"+datadir+"-"                # Name of the log file for this set of parameters
            for ind, val in enumerate(param_set):
                logfilename = logfilename+"-"+FORFILENAME[ind]+"_"+str(val)

            os.makedirs(resdirpath+"logs/", exist_ok=True)
            PATH_TO_LOG = resdirpath+"logs/"+logfilename+".txt"       # Where the logfile will be saved
            
            # Call the cmd line for this set of parameters
            cmd = [sys.executable, "-u", "code/Python_Script/scripts/merge_observations.py",
                                "--f", f"{preproc_dir}{datadir}",
                                "--planet", f"{param_set[0]}",
                                "--chunk_gap", f"{param_set[1]}",
                                "--show", f"{param_set[2]}"]
            
        ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
        with open(PATH_TO_LOG, "w") as f:
            temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in temp.stdout:
                f.write(ansi_escape.sub("", line))
    stp = temp.wait()
    if stp != 0:
        print("merge_obs error")
        exit()

def run_createmodels(create_mod_params, resdirpath):
    """Using the parameters indicated in the params file, runs the create_model code for 
    every single combinations of these parameters"""

    # Use itertool to make a list of all possible iterations
    create_mod_params["species_vmr"] = zip(create_mod_params["species"], create_mod_params["vmr"])
    del create_mod_params["species"]
    del create_mod_params["vmr"]

    PARAMS_ARRAY = list(it.product(*create_mod_params.values()))
    FORFILENAME = list(create_mod_params.keys())

    nb2 = len(PARAMS_ARRAY)
    count = 0
    # Loop over the parameters by looping into the array
    for param_set in PARAMS_ARRAY: 
        species = param_set[-1][0]

        vmr_list = [] 
        for nb_species in range(len(param_set[-1][1])):
            vmr_list.append(np.linspace(param_set[-1][1][nb_species][0], param_set[-1][1][nb_species][1], param_set[-1][1][nb_species][2]))

        vmr_list = list(it.product(*vmr_list))
        vmr = []
        for loop in vmr_list:
            string = f"{loop[0]}"
            if len(loop) > 1:
                for spec in loop[1:]:
                    string = f"{string},{str(spec)}"
            vmr.append(string)


        NB = nb2*len(vmr)
        for volmixrat in vmr:
            logfilename = "create_mod-species_"+species+"-vmr_"+str(volmixrat)+"-"                # Name of the log file for this set of parameters
            for ind,val in enumerate(param_set[:8]):
                logfilename = logfilename+"-"+FORFILENAME[ind]+"_"+str(val)
            
            os.makedirs(resdirpath+"logs/", exist_ok=True)
            PATH_TO_LOG = resdirpath+"logs/"+logfilename+".txt"       # Where the logfile will be saved
            
            # Call the cmd line for this set of parameters
            cmd = [sys.executable, "-u", "code/Python_Script/scripts/create_model_prt.py",
                                "--f", f"{resdirpath}",
                                "--planet", f"{param_set[0]}",
                                "--wl_range", f"{param_set[1]}",
                                "--species", f"{species}",
                                "--vmr", f"{volmixrat}",
                                "--T_int", f"{param_set[2]}",
                                "--radius", f"{param_set[3]}",
                                "--log_g", f"{param_set[4]}",
                                "--k_IR", f"{param_set[5]}",
                                "--rot", f"{param_set[6]}",
                                "--epsilon", f"{param_set[7]}",
                                "--star_file", f"{param_set[8]}",
                                "--show", f"{param_set[9]}"]
                
            ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
            with open(PATH_TO_LOG, "w") as f:
                temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                for line in temp.stdout:
                    f.write(ansi_escape.sub("", line))
                stp = temp.wait()
                if stp != 0:
                    print("create_models error")
                    exit()
            count+=1
            print(f"Model {count}/{NB} done.")

def run_weighting(weighting_params, resdirpath, resdirpath_mods, resdirpath_preproc):
    """Given the parameters given in the params.toml file, the data stored in the resdirpath_preproc
    folder and the models in the resdirpath_mods folder, calculate the SNR for each combination 
    using the weighted_ccf code."""
    os.makedirs(resdirpath, exist_ok=True)
    os.makedirs(resdirpath+"/ccfs", exist_ok=True)

    DATADIRS = os.listdir(resdirpath_preproc)
    DATADIRS.remove("logs")
    MODELS = os.listdir(resdirpath_mods)
    MODELS.remove("logs")
    c = 0
    with open(resdirpath+"all_SNR.txt", "w") as SNR_FILE:
        SNR_FILE.write("cut_telluric std_treshold peak_width crop_nm"
                   " wl_range species vmr T_int radius log_g k_IR rot epsilon model_planet" 
                   " min_rv vel_linspace err_weight anti_SNR weight_show peak_width CCF_peak anti_CCF_SNR CCF_SNR\n")


    for data in DATADIRS:
        for mod in MODELS:
            # Use itertool to make a list of all possible iterations
            PARAMS_ARRAY = list(it.product(*weighting_params.values()))
            count = len(DATADIRS)*len(MODELS)*len(PARAMS_ARRAY)

            # Get one file to input into --f with os.listdir
            all_obs = os.listdir(resdirpath_preproc+data)
            for i in all_obs:
                if i.endswith(".csv"):
                    datafile = i
                    break
                
            # Loop over the parameters by looping into the array
            for param_set in PARAMS_ARRAY: 
                logfilename = "weighting-"+str(c)               # Name of the log file for this set of parameters
                str_var = str(c)

                os.makedirs(resdirpath+"logs/", exist_ok=True)
                PATH_TO_LOG = resdirpath+"logs/"+logfilename+".txt"       # Where the logfile will be saved

                with open(resdirpath+"all_SNR.txt", "a") as SNR_FILE:
                    for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                        SNR_FILE.write(f"{dat} ")
                    for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                        SNR_FILE.write(f"{m} ")
                    for par in param_set:
                        SNR_FILE.write(f"{par} ")

                
                with open(resdirpath+"run_parameters.txt", 'a') as STORE_PARAMS:
                    STORE_PARAMS.write(f"{c} ")
                    for dat in re.findall(r"_([^_].*?)(?:(?<![_eE])-|$)", data):
                        STORE_PARAMS.write(f"{dat} ")
                    for m in re.findall(r"_((?:(?!_).)*?)(?:(?<![_eE])(?=-)|(?=\.csv$))", mod):
                        STORE_PARAMS.write(f"{m} ")
                    for par in param_set:
                        STORE_PARAMS.write(f"{par} ")
                    STORE_PARAMS.write("\n")
                    

                with open(resdirpath+"/obs_cut.txt", "a") as file:
                    file.write(f"{c}\n")

                # Call the cmd line for this set of parameters
                cmd = [sys.executable, "-u", "code/Python_Script/scripts/weighted_ccf.py", 
                                    "--f", f"{resdirpath_preproc+data+"/"+datafile}", 
                                    "--model", f"{resdirpath_mods+mod}",
                                    "--save_f", f"{resdirpath}/ccfs/{str_var}",
                                    "--min_rv", f"{param_set[0]}",
                                    f"--vel_linspace={param_set[1]}",
                                    "--err_weight", f"{param_set[2]}",
                                    "--anti_SNR", f"{param_set[3]}",
                                    "--show", f"{param_set[4]}"]

                ansi_escape = re.compile(r'\x1B\[[0-?]*[ -/]*[@-~]')        
                with open(PATH_TO_LOG, "w") as f:
                    temp = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
                    for line in temp.stdout:
                        f.write(ansi_escape.sub("", line))
                
                c+=1
                plotting(f"{resdirpath}/plots", f"{"/".join(resdirpath.split("/")[:-2])}/plots", f"{resdirpath}", f"{resdirpath}")
                print(f"Done {c}/{count} weightings")

    stp = temp.wait()
    if stp != 0:
        print("weighting error")
        exit()



# Run all and save to result folder
def run_all(parameters):
    # Make a folder to store the results
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/"+parameters["saving_info"]["resdirname"], exist_ok=True)

    shutil.copy("code/GridandPlot/params.toml", f"results/{parameters["saving_info"]["resdirname"]}/")
    
    # Launching the recursive preprocess
    PREPROCESS_PARAMS = parameters["pre_process"]
    RESDIRPATH_PREPROC = f"results/{parameters["saving_info"]["resdirname"]}/preprocess/"
    run_preprocess(PREPROCESS_PARAMS, RESDIRPATH_PREPROC)

    # Launching the recursive merge_obs
    MERGEOBS_PARAMS = parameters["merge_obs"]
    RESDIRPATH_MERGE = f"results/{parameters["saving_info"]["resdirname"]}/merge_obs/"
    run_mergeobs(MERGEOBS_PARAMS, RESDIRPATH_MERGE, RESDIRPATH_PREPROC)

    # Launching the recursive create_model
    CREATEMODS_PARAMS = parameters["create_model"]
    RESDIRPATH_MODS = f"results/{parameters["saving_info"]["resdirname"]}/models/"
    run_createmodels(CREATEMODS_PARAMS, RESDIRPATH_MODS)

    # Launching the model/data comparison
        #with plotting
    os.makedirs(f"results/{parameters["saving_info"]["resdirname"]}/weighting/plots", exist_ok=True)
    os.makedirs(f"results/{parameters["saving_info"]["resdirname"]}/plots", exist_ok=True)
    WEIGHTING_PARAMS = parameters["weighting"]
    RESDIRPATH_WEIGHT = f"results/{parameters["saving_info"]["resdirname"]}/weighting/"
    run_weighting(WEIGHTING_PARAMS, RESDIRPATH_WEIGHT, RESDIRPATH_MODS, RESDIRPATH_PREPROC)

    print("All Done !")

run_all(PARAMS)
