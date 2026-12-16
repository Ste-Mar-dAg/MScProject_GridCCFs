import os
import re
import tomllib
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np


def plotting(path_to_ccf, path_to_SNRs, resdirpath_ccfs, resdirpath_SNRs):
    """Takes where to plot individual SNR curves ("path_to_ccf"), where to plot peak SNRs
    averaged over different parameters ("path_to_SNRs"), where to find the CCF results 
    ("resdirpath_ccfs") and where to find the grid of all peak SNRs and the different
    models parameters ("resdirpath_SNRs"). Use this data to plot the individual SNRs
    and anti-SNR curves for each model comparisons, and the peak SNRs averaged over
    all parameters but one."""

    # Starting with peak SNRs
        # Getting the parameters of the run we want to plot things for
    paramfile = open("code/GridandPlot/params.toml", "rb")
    params = tomllib.load(paramfile)

    os.makedirs(path_to_ccf, exist_ok=True)
    os.makedirs(path_to_SNRs, exist_ok=True)

        # Get a list of all the parameters which had multiple values (no point in
            # plotting averaged peak SNRs over only one value)
    param_list = params.keys()

    params_to_plot = []
    for upper in param_list:
        for inner in params[upper].keys():
            if type(params[upper][inner]) == list and len(params[upper][inner]) > 1:
                params_to_plot.append((upper,inner))

    params_to_plot.remove(("best_fit", "param_to_compare"))
    all_data = pd.read_csv(resdirpath_SNRs+"all_SNR.txt", sep=" ")

        # If this plotting is being done after the interpolation run, we might want
            # to separate grid and interp models
    if "interp" in resdirpath_ccfs:
        mask = all_data["origin"] == "interp"
    else:
        mask = np.ones(all_data.shape, dtype=bool)

        # Then we can start the actual plotting
    for param in params_to_plot:
        if param[1] == "vmr":   # VMR gets plotted differently because it's paired with the species
            param_data = pd.DataFrame({"species": all_data["species"], param[1]: all_data[param[1]], "anti_CCF_SNR":all_data["anti_CCF_SNR"], "CCF_SNR":all_data["CCF_SNR"]})
            grouped_param = param_data.groupby("species")   # group by species
            lst_grps = grouped_param.groups.keys()

            for val in lst_grps:    # loop over the different species
                fig, (ax1, ax2) = plt.subplots(2,1)
                group = grouped_param.get_group(val)    # get the parameters and SNRs for that species
                per_vmr_groups = group.groupby("vmr")   # for each species, also sort through different VMR
                lst_vmrs = per_vmr_groups.groups.keys()
                for vmr in lst_vmrs:    # finally, for each VMR, get the mean and the standard deviation, and plot it
                    grp = per_vmr_groups.get_group(vmr)
                    ave_anti_CCF = np.mean(grp["anti_CCF_SNR"])
                    ave_CCF = np.mean(grp["CCF_SNR"])

                    std_dev_anti_CCF = np.std(grp["anti_CCF_SNR"], ddof=1)
                    std_dev_CCF = np.std(grp["anti_CCF_SNR"], ddof=1)

                    if "," not in vmr:  # If there are multiple species in this species group, vmr cannot be made into a float
                        vmr = float(vmr)

                    ax1.errorbar(vmr, ave_anti_CCF, yerr=std_dev_anti_CCF, fmt=".", markersize=3, capsize=3, elinewidth=1, color="red")
                    ax1.errorbar(vmr, ave_CCF, yerr=std_dev_CCF, fmt=".", markersize=3, capsize=3, elinewidth=1, color="green")
                    
                    ax2.errorbar(vmr, ave_CCF-ave_anti_CCF, yerr=std_dev_CCF, fmt=".", markersize=3, capsize=3, elinewidth=1, color="green")


                    # Then make the plot look nicer
                ax1.legend(labels=["anti CCF", "CCF"])
                ax2.legend(labels=["anti CCF substracted CCF"])
                ax1.grid()
                ax2.grid()
                ax2.set_ylabel(f"SNR")
                ax1.set_ylabel("SNR")
                ax2.set_xlabel(f"VMR")
                fig.savefig(path_to_SNRs+f"all_res_{val}_vmr.pdf", dpi=300, bbox_inches="tight")
                plt.close()


        else:   # For all the other parameters which do not need to be paired
            param_data = pd.DataFrame({param[1]: all_data[param[1]], "anti_CCF_SNR":all_data["anti_CCF_SNR"], "CCF_SNR":all_data["CCF_SNR"]})
            grouped_param = param_data.groupby(param[1])
            lst_grps = grouped_param.groups.keys()

            fig, (ax1,ax2) = plt.subplots(2,1)
            for val in lst_grps:      # once again, group per parameter value, get the mean, the standard deviation and plot
                group = grouped_param.get_group(val)
                ave_anti_CCF = np.mean(group["anti_CCF_SNR"])
                ave_CCF = np.mean(group["CCF_SNR"])

                std_dev_anti_CCF = np.std(group["anti_CCF_SNR"])
                std_dev_CCF = np.std(group["CCF_SNR"])

                try:            # some values contain letter, so we try to convert them to float by stripping the letters off
                    val = float(val)
                except ValueError:
                    try:
                        val = float(re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", val)[0])
                    except IndexError:
                        pass
                ax1.errorbar(val, ave_anti_CCF, yerr=std_dev_anti_CCF, fmt=".", markersize=5, elinewidth=1, capsize=3, color="red")
                ax1.errorbar(val, ave_CCF, yerr=std_dev_CCF, fmt=".", markersize=5, capsize=3, elinewidth=1, color="green")

                ax2.errorbar(val, ave_CCF-ave_anti_CCF, yerr=std_dev_CCF, fmt=".", markersize=5, capsize=3, elinewidth=1, color="green")

                # Make the plots look nicer
            ax1.legend(labels=["anti CCF", "CCF"])
            ax2.legend(labels=["anti CCF substracted CCF"])
            ax1.grid()
            ax2.grid()
            ax2.set_ylabel("SNR")
            ax1.set_ylabel("SNR")
            ax2.set_xlabel(f"{param[1]}")
            fig.savefig(path_to_SNRs+f"all_res_{param}.pdf", dpi=300, bbox_inches="tight")
            plt.close()

    # Then plotting individual CCF curves
    peak_kms = 70   # this is for the normalisation of the curve

        # Get the data
    path_to_results = resdirpath_ccfs+"ccfs/"
    res_files = os.listdir(path_to_results)

    for file in res_files:  # plot the data for each file which is actually a data file
        if ".ccf" in file:
            print(all_data[mask].head)
            print(int(file.split(".ccf")[0]))
            print(all_data[mask].iloc[int(file.split(".ccf")[0])].tolist())
            run_params = all_data[mask].iloc[int(file.split(".ccf")[0])].tolist()   # get the parameters from the big everything file
            data = pd.read_csv(path_to_results+file)                                # and the dataset

            peak_out = data['velocity'].between(-peak_kms-30, peak_kms+30)      #this is for the normalisation

            # We want the figure title to show the parameters we are interested in
            fig_title = ""
            par_names = ["species", "vmr", "T_int", "radius", "log_g", "k_IR", "rot", "epsilon"]
            for n,par in enumerate(run_params[6:14]):
                fig_title = f"{fig_title} {par_names[n]}-{par}"

            # Then plot, with normalisation of both CCF and anti CCF 
            fig, ax = plt.subplots(1,1)
            ax.set_title(fig_title)
            ax.plot(data["velocity"], data["ccf"]/data["anti_ccf"][~peak_out].std(), color="green", label="ccf")
            ax.plot(data["velocity"], data["anti_ccf"]/data["anti_ccf"][~peak_out].std(), color="red", label="anti ccf")
            ax.axhline(run_params[-1], linestyle="--", linewidth=1, color="black", label= "peak SNR")
            ax.legend()
            ax.grid()
            ax.set_xlabel("Velocity (km/s)")
            ax.set_ylabel("SNR")
            fig.savefig(path_to_ccf+f"{file.split(".ccf")[0]}.pdf", dpi=300, bbox_inches="tight")
            plt.close()
            
if __name__=="__main__":
    plotting("results/first_run_H2O,CO/interp/new_weightings/plots/", "results/first_run_H2O,CO/interp/plots/", "results/first_run_H2O,CO/interp/new_weightings/", "results/first_run_H2O,CO/interp/new_weightings/")