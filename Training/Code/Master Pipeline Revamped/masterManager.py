# region ABOUT
# ===================================================================================================
# > This script handles running five experiments to verify the effect of random augmentations on training data. Each experiment involves splitting the data into training and testing sets, augmenting the training data, and then training a model using the augmented data. The script uses multiprocessing to run each experiment in a separate process, ensuring that memory is cleared between experiments. The results of each experiment are saved in separate directories for later analysis. The script also includes error handling to check for successful completion of each step and to catch any critical errors that may occur during the subprocess execution.

# > Adjusted from manager.py by Dylan Farge.
# ===================================================================================================
# endregion

print("\n\n" + "="*160 + "\n" + "="*160 + "\n\n")

# region IMPORTS
import sys
import os
import multiprocessing
import numpy as np
from pathlib import Path
from datetime import datetime
from masterUtils import check_directory, checkExist
from masterRunModel import runModel
import masterProcess as process
from masterDataAugmentation import augmentData, splitData, copySplitData
from masterSearchSummary import summarise_stage, save_summary
# endregion

# region PATHS
from paths import RESULTSDIRECTORY, SOURCEDATADIRECTORY, REVIEW_FILE
# endregion

# region BOOLS
from bools import TRAINING
# endregion

# region SEARCH SETTINGS
# > One run goes through all three stages in order. Each stage picks its configs from the previous stage's validation
# > results (mean over folds of the lowest validation loss), so the test set is only used in the FINAL stage.
# |  COARSE: lr x reg grid (weight decay fixed) on the 7 representative inputs, 2 folds, no transfer learning, no testing.
# |  FINE:   lr only, +-half a decade around each representative input's COARSE best (its reg kept), 5 folds.
# |  FINAL:  the FINE best of each input's representative, all 15 inputs, 5 folds, then transfer learning and testing.
# > Why this grid (from Experiment 1 on the uncleaned data): the learning rate changed the best validation loss by 0.3-0.8,
#   while reg and weight decay changed it by only 0.005-0.02, below the fold-to-fold std (0.03-0.08). lr = 1e-2 never
#   trained and lr = 1e-5 never won, and channel orders of the same surveys (e.g. FN and NF) found the same optimum.
STAGES = ["COARSE", "FINE", "FINAL"] # | Remove stages from the front to start later (their results must already exist)
EPOCH_CEILING = 100
from constants import EXPERIMENT_NUMBER, STAGE_FOLDS # | Set the experiment number and fold counts in constants.py

ALL_SURVEYS = ["FIRST", "NVSS", "LoTSS", "FL", "LF", "FN", "NF", "LN", "NL", "FLN", "FNL", "NLF", "NFL", "LNF", "LFN"]
SEARCH_SURVEYS = ["FIRST", "NVSS", "LoTSS", "FL", "FN", "LN", "FLN"] # | One per survey combination: each stands in for its channel-order permutations

# > COARSE
COARSE_LEARNING_RATE_RANGE = [1e-4, 3e-4, 1e-3]
COARSE_REGULARISATION_RANGE = [0.0, 1e-3, 1e-2] # | L2 coefficient on the Dense(500) layer
WEIGHT_DECAY = 1e-2 # | AdamW decoupled weight decay, fixed (not searched)
COARSE_WEIGHT_DECAY_RANGE = [WEIGHT_DECAY]

# > Optional manual overrides as (lr, reg, wd). Leave as None to take the value from the previous stage's results.
FINE_CENTRES = {survey: None for survey in SEARCH_SURVEYS} # | Only the lr of a centre is refined
BEST_PARAMETERS = {survey: None for survey in ALL_SURVEYS}

STAGE_SETTINGS = { # | (surveys, max_folds, run_transfer, run_testing)
    "COARSE": (SEARCH_SURVEYS, STAGE_FOLDS["COARSE"], False, False),
    "FINE": (SEARCH_SURVEYS, STAGE_FOLDS["FINE"], False, False), # | Channel-order permutations reuse their representative's result
    "FINAL": (ALL_SURVEYS, STAGE_FOLDS["FINAL"], True, True),
}
# endregion

# region SEARCH HELPERS
def representative_survey(survey):
    '''
    Returns the searched input whose result an input uses: the search survey with the same set of surveys, in any channel order (e.g. LF uses FL, NF uses FN, NL uses LN, every trio uses FLN).
    '''
    for representative in SEARCH_SURVEYS:
        if len(survey) > 1 and len(representative) == len(survey) and set(representative) == set(survey):
            return representative
    return survey

def fine_grid(lr, reg, wd):
    '''
    Returns the (lr, reg, wd) configs of the FINE stage: the COARSE best learning rate and half a decade either side, with the
    COARSE best regularisation and the fixed weight decay kept.
    '''
    half_decade = np.sqrt(10)
    lrs = [lr / half_decade, lr, lr * half_decade]
    return [(l, reg, wd) for l in lrs]
# endregion

# region DATA CHECKS
def check_no_rejected_sources(data_directory):
    '''
    Stops the run if a saved split still holds a source marked "no" in the morphology review. Saved splits are reused
    without being rebuilt, so a split made before the review (or before remove_noisy_images) would otherwise be used silently.
    '''
    import json
    with open(REVIEW_FILE, "r", encoding="utf-8") as f:
        decisions = json.load(f)["decisions"]
    rejected = {int(source) for source, decision in decisions.items() if decision == "no"}
    for kind in ["train_val", "test"]:
        names_file = os.path.join(data_directory, f"names_{kind}.npy")
        if not os.path.exists(names_file):
            continue
        names = {int(name) for name in np.load(names_file, allow_pickle=True)}
        stale = sorted(names & rejected)
        if len(stale) > 0:
            print(f"ERROR: {names_file} holds {len(stale)} sources rejected in the morphology review (e.g. {stale[:5]}).")
            print("This split was made before the rejected sources were removed. Delete or move it and rerun to rebuild it.")
            sys.exit(1)
    print(f"Checked {data_directory}: no rejected sources.")
# endregion

# region STAGES
def best_parameters(stage):
    '''
    Returns {survey: (lr, reg, wd)} with the lowest mean validation loss in the given stage, and saves that stage's full ranking.
    '''
    summary = summarise_stage(stage, EXPERIMENT_NUMBER, n_folds=STAGE_SETTINGS[stage][1]) # | Only configs with every fold finished are ranked
    save_summary(summary, stage, EXPERIMENT_NUMBER)
    best = summary[summary["rank"] == 1]
    return {row["survey"]: (row["lr"], row["reg"], row["wd"]) for _, row in best.iterrows()}

def build_configs(stage):
    '''
    Returns {survey: [(lr, reg, wd), ...]} for the given stage.
    '''
    surveys = STAGE_SETTINGS[stage][0]

    if stage == "COARSE":
        grid = [(lr, reg, wd) for lr in COARSE_LEARNING_RATE_RANGE for reg in COARSE_REGULARISATION_RANGE for wd in COARSE_WEIGHT_DECAY_RANGE]
        return {survey: grid for survey in surveys}

    if stage == "FINE":
        centres = best_parameters("COARSE")
        centres.update({survey: value for survey, value in FINE_CENTRES.items() if value is not None})
        configs = {}
        for survey in surveys:
            representative = representative_survey(survey)
            if representative not in centres:
                raise ValueError(f"No COARSE result for {representative}, which {survey} needs as its FINE centre.")
            print(f"FINE centre for {survey} (from {representative}): lr={centres[representative][0]:.3g}, reg={centres[representative][1]:.3g}, wd={centres[representative][2]:.3g}")
            configs[survey] = fine_grid(*centres[representative])
        return configs

    if stage == "FINAL":
        best = best_parameters("FINE")
        configs = {}
        for survey in surveys:
            if BEST_PARAMETERS.get(survey) is not None:
                parameters = BEST_PARAMETERS[survey]
            else:
                representative = representative_survey(survey)
                if representative not in best:
                    raise ValueError(f"No FINE result for {representative}, which {survey} uses.")
                parameters = best[representative]
            print(f"FINAL parameters for {survey} (from {representative_survey(survey)}): lr={parameters[0]:.3g}, reg={parameters[1]:.3g}, wd={parameters[2]:.3g}")
            configs[survey] = [parameters]
        return configs

    raise ValueError(f"Unknown stage: {stage}")

def run_in_process(args, description):
    '''
    Runs masterRunModel.runModel in a fresh process. Each process exits when its run is done, so all GPU memory is
    released between runs instead of building up until TensorFlow runs out.
    '''
    p = multiprocessing.Process(target=runModel, args=args)
    p.start()
    p.join()

    # > Check if the process crashed
    if p.exitcode != 0:
        print(f"CRITICAL: {description} crashed with exit code {p.exitcode}. Rerun the script to resume: finished runs are skipped.")
        sys.exit(p.exitcode)

def run_stage(stage):
    surveys, max_folds, run_transfer, run_testing = STAGE_SETTINGS[stage]
    configs = build_configs(stage)

    experiments = []
    for survey in surveys:
        for lr, reg, wd in configs[survey]:
            experiments.append((EPOCH_CEILING, survey, float(lr), float(reg), float(wd)))

    print("~"*160 + "\n")
    print(f">>>>> Starting stage {stage} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} <<<<< \n")
    print(f"Surveys: {len(surveys)} | configs: {len(experiments)} | folds: {max_folds} | model fits before transfer learning: {len(experiments) * max_folds} | transfer learning: {run_transfer} | testing: {run_testing}")
    print("~"*160 + "\n")

    training_dir = stage_directory(stage) / "Training"

    # > Training: one process per config. Finished configs are skipped here, before starting a process for them.
    for i, experiment in enumerate(experiments):
        epoch_ceiling, survey, lr, reg, wd = experiment
        folder = process.folder_construct(base_model="NONE", model=survey, surveys=survey, lr=lr, base_reg=reg, reg=reg, wd=wd, epoch_ceiling=epoch_ceiling, save_dir=str(training_dir))
        if os.path.exists(os.path.join(folder, "best_epoch.npy")):
            print(f"{stage} config {i+1}/{len(experiments)} already trained, skipping.")
            continue
        print(f"\n>>>>> {stage} config {i+1}/{len(experiments)} <<<<<")
        run_in_process(([experiment], EXPERIMENT_NUMBER, stage, max_folds, False, False), f"{stage} config {i+1}/{len(experiments)}")

    # > Transfer learning: one process per base model
    if run_transfer:
        base_folders = sorted(folder for folder in training_dir.iterdir() if folder.is_dir() and folder.name.startswith("baseNONE_"))
        for i, folder in enumerate(base_folders):
            print(f"\n>>>>> {stage} transfer learning from base {i+1}/{len(base_folders)}: {folder.name} <<<<<")
            run_in_process(([], EXPERIMENT_NUMBER, stage, max_folds, True, False, str(folder)), f"Transfer learning from {folder.name}")

    # > Testing: one process per trained model (scratch and transfer)
    if run_testing:
        model_folders = sorted(folder for folder in training_dir.iterdir() if folder.is_dir())
        for i, folder in enumerate(model_folders):
            print(f"\n>>>>> {stage} testing model {i+1}/{len(model_folders)}: {folder.name} <<<<<")
            run_in_process(([], EXPERIMENT_NUMBER, stage, max_folds, False, True, str(folder)), f"Testing {folder.name}")

    print("~"*160 + "\n")
    print(f">>>>> Finished stage {stage} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} <<<<< \n")
    print("~"*160 + "\n")

def stage_directory(stage):
    '''
    The folder a stage saves to: Search_<stage> for the searches, the experiment folder itself for FINAL (same as masterRunModel.runModel).
    '''
    experiment_directory = Path(RESULTSDIRECTORY) / f"Experiment_{EXPERIMENT_NUMBER}"
    return experiment_directory if stage == "FINAL" else experiment_directory / f"Search_{stage}"
# endregion

# region MAIN
def main():
    # > Keep existing results and data, so a later stage never wipes an earlier one. Delete folders by hand to start over.
    if TRAINING: check_directory(RESULTSDIRECTORY, replace=False)
    if TRAINING: check_directory(SOURCEDATADIRECTORY, replace=False)

    start_time = datetime.now()
    print(f"Starting Master Manager at {start_time.strftime('%Y-%m-%d %H:%M:%S')} \n\n\n")

    # === Prepare Data ===
    sourceDataExist = checkExist(SOURCEDATADIRECTORY, num_files=6)
    if TRAINING:
        if sourceDataExist == False:
            splitData(SOURCEDATADIRECTORY) # | Split data into training and testing sets, and do not repeat for every experiment.
        else: print(f"Source data already exists in {SOURCEDATADIRECTORY}, proceeding with training.")
        check_no_rejected_sources(SOURCEDATADIRECTORY)

    EXPERIMENTDIRECTORY = os.path.join(RESULTSDIRECTORY, f"Experiment_{EXPERIMENT_NUMBER}")

    augmentDataExist = checkExist(os.path.join(EXPERIMENTDIRECTORY, "Data"), num_files=7)
    if TRAINING:
        if augmentDataExist == False:
            copySplitData(SOURCEDATADIRECTORY, EXPERIMENTDIRECTORY) # Copy source data into experiment folder
            augmentData(os.path.join(EXPERIMENTDIRECTORY, "Data")) # Augment the data in the experiment folder
        else: print(f"Augmented data already exists in {os.path.join(EXPERIMENTDIRECTORY, 'Data')}, proceeding with training.")

    # > Check that the augmentation process completed successfully by verifying the existence of the expected output files.
    required_file = os.path.join(EXPERIMENTDIRECTORY, "Data", "X_train_val.npy")
    if not os.path.exists(required_file):
        print(f"ERROR: Augmentation failed! {required_file} not found.")
        sys.exit(1)
    if TRAINING: check_no_rejected_sources(os.path.join(EXPERIMENTDIRECTORY, "Data"))

    # === Run Stages ===
    for stage in STAGES:
        run_stage(stage)

    print(f"All stages finished in {datetime.now() - start_time}.")
    print("=" * 160 + "\n" + "=" * 160 + "\n\n")
# endregion

if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    main()
