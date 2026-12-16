Introduction : 
Overreaching code which recursively call the python files necessary to go from CRIRES+ spectroscopic observations in the form of a planetary spectra to a cross-correlation signal to noise ratio between the observations and a sets of models depending on the parameters input.

See the structure bellow, only the files within "GridandPlot" are within this repository, so this code is NOT executable.
To do so, it calls the different folders in a linux command line, and so it must be launched in a linux machine. 
It can sometimes throw an Out of Memory error because of a scipy interpolation within petitRADTRANS, lowering the size of "wl_range" or increasing swap memory can solve this problem.
Structure:
- code
	- GridandPlot
		- grid.py
		- params.py
		- plots.py
		- interp.py
		- injection_grid.py

	- Python_Script
		- scripts
			- preprocess_data.py
			- merge_observations.py
			- create_model_prt.py
			- weighted_ccf.py
			- run_mcmc.py
			- pseudo_injection.py
			- create_rot_grid.py
			- estimate_ccf_error.py
			- plot.py
		- utils
			- __init__.py
			- cross_correlation_tools.py
			- fancy_args.py
			- fancy_print.py
			- rotational_broadening.py
			- velocity_correction.py

- data
	- <planet_obs1>
		- <obs1_anti.dat>
		- <obs1_noanti.dat>
	- <planet_obs2>
		- ...
	- ...
	- <cleaned star spectra.dat>

It adds a <results> folder to this root directory.

Parameters:
It takes the parameters from the params.toml files. These parameters must be within lists. Some parameters can take multiple values for one same inputs, these must be in the form "val1,val2". If a list contains multiple values, the code will run over all possible combinations and pull the results into different folders in <results>. The different parameters are these :

- saving_info : information to save the output of this particular run, within the <results> directory
	- resdirname <str> : name of the directory to save results to

- pre_process : parameters for the pre_processing, it pulls the data from  the <data> directory and saves it to a folder named <preprocess> within the <resdirname> folder
	- cut_telluric <0 or 1> : whether to cut tellurics, 0 is false, 1 is true
	- std_threshold <float> : number of standard deviations to cut the data at to remove outliers which could skew the data
	- peak_width <int> : size of the peak in pixels
	- crop_nm <float> : how much to crop at the end of chunks in nm to remove bad data
	- star_folder <str> : path to the cleaned stellar spectra

- merge_obs : parameters to merge the observations together, it pulls the cleaned data from the <preprocess> folder described above
	- planet <str> : name of the planet the observations are for
	- chunk_gap <float> : treshold to split the spectra into chunks
	- show <0 or 1> : show the figures as the code runs, 0 is false, 1 is true

- create_model : parameters to create the model spectra for different species. The model is created on an hydrogen/helium base
	- planet <str> : planet the model will be compared to
	- wl_range <str> : as "wav1,wav2", wavelength range to create the model for
	- species <str> : as "species" or "species1,species2", list of species to include in the model
	- vmr <str> : as "vmr" or "vmr1,vmr2" depending on the number of species included. Volume mixing ratio of the different species in the model
	- T_int <float> : temperature of the planet/model
	- radius <float> : radius of the planet
	- log_g <float> : log g of the planet
	- k_IR <float> : atmosphere opacity of the planet, includes cloud opacity
	- rot <float> : radial velocity of the planet
	- epsilon <float> : limb darkening
	- star_file <str> : path to the cleaned stellar spectra
	- show <0 or 1> : show the figures as the code runs, 0 is false, 1 is true

- weighting : parameters for the weighting of the importance of different observations and the cross-correlation
	- min_rv <float> : minimum ratio between the radial velocity of the star and its maximum radial velocity, cuts out observations in which the planet is too close to its star
	- vel_linspace <list> : parameters to use in linspace to make a list of velocities to include in the cross-correlation
	- err_weight <0 or 1> : wether to use additional weighting based on noise, 0 is false, 1 is true
	- anti_SNR <0 or 1> : wether to calculate the CCF and SNR for the observations in which there is no planet 
	- planet <str> : planet the observations and CCF/SNR are for


Running:
The code first imports the parameters from the params.toml file. It then call a function <run_all>, which takes the parameters as input and run all four subprocesses to treat the data, create the models and compare the data and models.
- imports the parameters from the params.toml file
- calls run_all
run_all: (parameters <dict>)
	- creates the <results> and <resdirname> folders
	- get the preprocess parameters and creates a preprocess results directory path
	- calls run_preprocess:
	run_preprocess: (preprocess_params <dir>, resdirpath_preproc <str, path>)
		- makes a list of all possible combinations of parameters
		- runs a for loop for each possible sets of parameters
			- creates a log file for each run named by the values of the parameters, within a <logs> folder
			- calls a linux command on the terminal, which calls preprocess_data.py with the right parameters, and output the results to the <results/resdirname/preprocess> directory and the log to the log file within that directory's log directory
			- if the command ends in an error, the whole code exits
	- gets the merge_obs parameters and creates a merge_obs results directory path
	- calls run_mergeobs
	run_mergeobs: (mergeobs_params <dict>, resdirpath_merge <str, path>, resdirpath_preproc <str, path>)
		- get a list of treated data from the <preprocess> results directory
		- get a list of all possible combinations of parameters
		- runs two nested for loops over the treated data and the combination of parameters
			- creates a log file for each run named by the value of the parameters, within a <logs> folder
			- calls a linux command on the terminal, which calls merge_observations.py with the right parameters, and output the results to the <results/resdirname/preprocess> directory and the log to the <results/resdirname/merge_obs> logs directory
			- if the command ends in an error, the whole code exits

	- get the create_models parameters and create a model folder within the results directory
	- calls run_createmodels
	run_createmodels: createmods_params <dict>, resdirpath_mods <str, path>
		- get a list of all possible combinations of parameters
		- runs a for loop over the possible combinations
			- creates a log file for each run named by the value of the parameters, within a <logs> folder
			- calls a linux command line on the terminal, which calls create_models_prt.py with the right parameters, and output the results to the <results/resdirname/models> directory along with the logs
			- if the command ends in an error, the whole code exits
	- gets the weighting parameters and create a weighting results directory path
	- calls run_weighting
	run_weighting: (weighting_params <dict>, resdirpath_weight <str, path>, resdirpath_mods <str, path>, resdirpath_preproc <str, path>)
		- make a list of all the models and all the differently treated data sets
		- runs two nested for loops over each model and each datasets
			- creates a list of all possible parameters combinations
			- runs a for loop over each combination
				- creates a log file for each run named by the value of the parameters, within a <logs> folder
				- calls a linux command on the terminal, which calls weighted_ccf.py with the right parameters, and output the results to the <results/resdirname/weighting> directory along with the logs
				- saves both the resulting ccfs and a grid of all results and their parameters
				- calls plotting, from plot.py
				- plotting: (path_to_ccf <str, path>, path_to_SNRs <str, path>, resdirpath_ccfs <str, path>, resdirpath_SNRs <str, path>
					- for every parameters which had multiple possible values in the params.toml file, plot those parameters against the SNR and anti SNR averaged over every other combination of parameters
					- including species and vmr
					- plots individual ccfs curves on both the planet side and the anti side
					- saves the first set of plots to resdirpath_to_SNRs and the second set to resdirpath_ccfs
			- if the command ends in an error, the whole code exits


The interp.py file is launched individually, separately from the other files. It takes a grid of pre-run parameters for which we already have peak SNR and anti SNR, and fit that grid to a second degree polynomial to find the best fit parameters. It then re-runs model comparison around that best fit until the position of the peak SNR varies by less than a certain amount between runs. It is a set of five functions which are called one after the others, before plotting again as described in the 'weighting_ccfs' part above.

- get_best_paramset_Tint_kIR: finds the best fit values of the temperature Tint and the opacity kIR
	- copy previous results from the "all_SNR" file created when running the first grid to add our new results to it
	- run models comparison until the peak SNR position changes by less than an amount or after a number of iteration
		- get the means SNR and anti-SNR over every other parameters for each pair of Tint and kIR we have values for, weighted with the difference between SNR and anti-SNR to counteract the effect of the telluric lines which appear on both sides
		- fit a second degree 2D polynomial to this grid of values and find the maximum
		- plot this fit in the <interp> directory
		- get new values to run the model comparison for, which depend on the difference between the maxima of the previous fits
		- cap those values so that they cannot take on unphysical values
		- get new models for all these values
		- weight them as described previously
		- start the loop again until one of the conditions is reached
	- return best fit values for Tint and kIR

- use_MCMC_for_RV_eps: (best_Tint <float>, best_kIR <float>) find the best fit values for the rotational velocity and the limb darkening with a MCMC and broadening one model instead of re-making models
	- create a model with best fit values from previous runs and no broadening
	- run pre-made code which runs this MCMC and returns the best fit values for rot and eps, along with some plots, saved to an <mcmc> result folder

- check_best_paramset_rot_rad: (best_Tint <float>, best_kIR <float>, best_RV <float>, best_eps <float>) check the best fit parameter for the rotational velocity and attempt to find a best fit for the radius (it doesn't try very hard)
	- see Tint and k_IR fit but for rot and radius, and with much fewer loops

- get_best_vmr: (best_Tint <float>, best_kIR <float>, best_RV <float>, best_rad <float>, best_eps <float>) find the best fit values for the vmr of molecular species which were in the first grid, using best fit values from the previous functions
	- see Tint and k_IR fit, but for vmr and only in 1D along the vmr dimension instead of 2D

- get_other_vmrs: (lst_species <list of str>, best_Tint <float>, best_kIR <float>, best_RV <float>, best_rad <float>, best_vmrs <list of float>, best_eps <float>) find the best fit for any molecule in the lst_species variable
	- creates a set of models with the best fit from previous functions and a very broad range of vmrs
	- compare them to the data
	- then iterate as the T_int/k_IR fit and the subsequent ones do

		
Then injection_grid.py also runs individually, and is used to obtain a minimum and maximum detectable VMRs for species that were not observed with any significance in the previous interpolation step.

- get_injected_data: (species <int>, min_vmr <float>, max_vmr <float>, best_params <dict> takes a species, a minimum vmr and a maximum vmr and a dictionnary containing the best temperature, radius, opacity, limb darkening and rotational velocity from the previous steps and returns data injected with models corresponding to these parameters
	- make models according to the given parameters for 10 VMR values between min_vmr and max_vmr
	- call a linux command to run pseudo_injection.py to inject the data with the model, and save it to separate files
	- call a linux command to run weighted_ccf.py with the right parameters to get a CCF from a comparison between the injected data and the model, for all injected data/model pairs

- get_fit: (species <int>) get the data produced in the previous step, and fit it to a polynomial to find when a signal is detected
	- get the SNRs and anti-SNRs from the previous step
	- fit a polynomial to the SNRs weighted with the difference with the anti-SNRs
	- plot it
	- find when the SNR to anti-SNR difference is bigger than 4 and take the minimum and maximum values where that is the case as the observable minimum and maximum VMRs for that species

