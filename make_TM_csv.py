#!/usr/bin/env python3

import os
import sys
import math
import random
from functools import partial
from concurrent.futures import ProcessPoolExecutor, as_completed
#from concurrent.futures import ThreadPoolExecutor, as_completed

from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import awkward as ak
#import uproot

# ML & metrics
from xgboost import XGBClassifier

# progress
from tqdm import tqdm

# local project imports
from parameterSet import *
from utilities import *

#when want to see all values 
#pd.set_option("display.max_columns", None)

###############################################################################
np.random.seed(42)
STRICT_MODE = False   # will throw error if a file is not found 
#units : pb^-1 
# YEAR = "2018"
# LUMI = 59823.0

# YEAR = "2017"
# LUMI = 41478.0

# YEAR = "20161"
# LUMI = 19664.0

YEAR = "20162"
LUMI = 16978.0
   
#TM_TYPE = "MC_10mm"
#TM_TYPE = "MC_0p3mm"
TM_TYPE = "DATA_10mm"
#TM_TYPE = "DATA_0p3mm"

#FN_TM = TM_MC_10mm_2018 #got; roughly 2mil events (too much? not enough?)
#FN_TM = TM_MC_0p3mm_2018 #1272657 events
#FN_TM = TM_MC_10mm_2017 #2,617,929 events  
#FN_TM = TM_MC_0p3mm_2017 #1068088 events
#FN_TM = TM_MC_10mm_20161 #1514262 events 
#FN_TM = TM_MC_0p3mm_20161 # 636075 events
#FN_TM = TM_MC_10mm_20162 #1372524 events
#FN_TM = TM_MC_0p3mm_20162 #745027 events

#FN_TM = TM_DATA_10mm_2018 # 1174656 events 
#FN_TM = TM_DATA_0p3mm_2018 #377,869 < cant get much larger than this :(
#FN_TM = TM_DATA_10mm_2017 #1628829 
#FN_TM = TM_DATA_0p3mm_2017 #468,927
#FN_TM = TM_DATA_10mm_20161 #729322
#FN_TM = TM_DATA_0p3mm_20161  #184245
FN_TM = TM_DATA_10mm_20162 #598502
#FN_TM = TM_DATA_0p3mm_20162 #148074

# model files (adjust paths if you store models elsewhere)
MODEL_PATHS = {
    "official": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_1718.model", #this is V13
    # "m2018": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2018.model",
    # "m2017": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2017.model",
    # "m2016": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2016.model",
    #"m17p18": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2017p18.model",
    #"mrun2": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_run2.model",
    # "m17p18": "bdt_output_test/bdt_V15_1mm_2017_2018.model",
    # "mrun2": "bdt_output_test/bdt_V15_1mm_Run2.model",
}

#final CSV output path
OUTPUT_CSV = "dataframes/X_DF_using1mmBDT_%s_wphotontrig_sig1fb_fullsellep1fbxsec_TM_%s_TEST.csv"%(TM_TYPE, YEAR)

# features expected by the BDT (must be in same order used when training)
MODEL_FEATURES = ["pertk_bs2derr", "leading_leppt_inSV", "leading_lepnsigmadxy_inSV",
                  "avgptnoleptk", "trackpairdravg"]

# final column order to write (check order?)
COLUMN_NAMES = ['weight',
                'ntracks', 'avgptnoleptk', 'leading_leppt_inSV', 'leading_leptype_inSV', 'leading_lepiso_inSV', 'leading_lepID_inSV',
                'leading_lepnsigmadxy_inSV', 'leading_lepdxy_inSV', 'leading_lepdxyerr_inSV',
                'leading_lepeta_inSV', 'leading_lepphi_inSV', 'leading_lephltmatched_inSV', 'leading_leppasstrigpt_inSV', 'leading_jetlep_pairdr',
                'rescale_bs2derr', 'trackpairdravg', 'tmw_movedist2d', 'tmw_movedist3d', 'tmw_jetsumpt', 'tmw_jeteledR', 'tmw_jetmudR',
                'pass_reliso', 'pertk_bs2derr', 'bs2ddist', 'BDT_score', 'type', 'label']

#'BDT_score_year', 'BDT_score_17p18', 'BDT_score_run2',
# number of parallel workers; None => cpu_count()
N_WORKERS = None

###############################################################################

_WORKER_MODELS = {}

def _worker_init(model_paths: Dict[str, str]):
    """Initializer that runs in each worker process to load models into global dict."""
    global _WORKER_MODELS
    _WORKER_MODELS = {}
    
    for key, path in model_paths.items():
        clf = XGBClassifier(n_jobs=1, random_state=42)
        clf.load_model(path)
        _WORKER_MODELS[key] = clf
    # small RNG seed for reproducibility in each worker
    random.seed(42 + (os.getpid() % 1000))


###############################################################################
#Helper Functions 

def _filter_lowpt(sig_leppt_histo, df: pd.DataFrame) -> pd.DataFrame:
    """
    create conditional logic to keep a subset of low pT leptons in TM data and MC; 
    if pT >= 100 : automatically keep 
    if pT < 100 : keep based on shape probability -> calculated based on stopld M200 ctau1mm 
    """
    print("let's start filtering...")
    #prepare normalized histograms to compute their ratio
    bins = np.linspace(0, 500, 51)
    #sig_leppt_histo, _ = np.histogram(df_sig["leading_leppt_inSV"], bins=bins, density=True)
    tm_leppt_histo, _ = np.histogram(df["leading_leppt_inSV"], bins=bins, density=True)

    with np.errstate(divide="ignore", invald="ignore"):
        ratio = np.where(tm_leppt_histo > 0, sig_leppt_histo / tm_leppt_histo, 0.0)
        
    #scale probabilities to be between 0 and 1 
    bin_edges = bins
    max_ratio_under_100 = np.max(raw_ratio[bin_edges[:-1] < 100])
    prob_keep = raw_ratio / max_ratio_under_100 
    prob_keep = np.clip(prob_keep, 0, 1) # cap at 1.0 
    
    #map probabilities to dataframe
    bin_indices = np.digitize(df["leading_leppt_inSV"], bins) -1
    bin_indices = np.clip(bin_indices, 0, len(prob_keep) -1)
    df['keep_prob'] = prob_keep[bin_indices]
    df['final_prob'] = np.where(df["leading_leppt_inSV"] >= 100, 1.0, df['keep_prob'])
    
    #now time to filter 
    rng = np.random.default_rng(seed=42)
    random_throws = rng.random(len(df))
    
    df_filtered = df[random_throws < df['final_prob']].copy()
    df_filtered = df_filtered.drop(columns=['keep_prob', 'final_prob'])
    print(f"filtering complete! Working with: {df_filtered.shape[0]}")

    return df_filtered 

def _pass_reliso(df: pd.DataFrame) -> np.ndarray:

    leptype = df["leading_leptype_inSV"].to_numpy()
    lepeta = df["leading_lepeta_inSV"].to_numpy()
    lepiso = df["leading_lepiso_inSV"].to_numpy()
    leppt = df["leading_leppt_inSV"].to_numpy()

    is_e = (leptype == 1)
    is_mu = (leptype == 0)

    e_eta_barrel = is_e & (np.abs(lepeta) <= 1.479)
    e_eta_endcap = is_e & (np.abs(lepeta) > 1.479)

    cond_barrel = lepiso < (0.0287 + 0.506 / leppt)
    cond_endcap = lepiso < (0.0445 + 0.963 / leppt)
    cond_mu = lepiso < 0.10

    pass_reliso = (e_eta_barrel & cond_barrel) | (e_eta_endcap & cond_endcap) | (is_mu & cond_mu)

    # handle nan/inf in leppt -> mark as False
    pass_reliso = np.where(np.isfinite(leppt), pass_reliso, False)

    return pass_reliso

def _safe_replace_inf_nan(df: pd.DataFrame, cols: List[str]):
    """
    Replace +/-inf and NaN in specified columns with np.nan and then dropna on those columns.
    """
    for c in cols:
        if c in df.columns:
            df[c].replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(subset=cols, inplace=True)
    return df

def _compute_vars(df: pd.DataFrame):
    """
    Add variables to dataframe: pertk_bs2derr, avgptnoleptk -> avgptnoleptk (rename)
    """
    # rename if necessary
    if "avgptnolep" in df.columns and "avgptnoleptk" not in df.columns:
        df = df.rename(columns={"avgptnolep": "avgptnoleptk"})

    # rename if necessary
    if "v_ntracks" in df.columns and "ntracks" not in df.columns:
        df = df.rename(columns={"v_ntracks": "ntracks"})

    # rename if necessary
    if "v_rescale_bs2derr" in df.columns and "rescale_bs2derr" not in df.columns:
        df = df.rename(columns={"v_rescale_bs2derr": "rescale_bs2derr"})
        
    # pertk_bs2derr = rescale_bs2derr * sqrt(ntracks)
    df["pertk_bs2derr"] = df["rescale_bs2derr"] * np.sqrt(df["ntracks"])

    # bs2ddist for trackmover : sqrt(v_rescale_x^2 + v_rescale_y^2)
    df["bs2ddist"] = np.sqrt(df["v_rescale_x"]*df["v_rescale_x"] + df["v_rescale_y"]*df["v_rescale_y"])
    
    # nmlepavgpt = (avgpt*ntracks - leading_leppt_inSV) / (ntracks-1)
    #df["nmlepavgpt"] = (df["avgpt"] * df["ntracks"] - df["leading_leppt_inSV"]) / (df["ntracks"] - 1)
    return df


# def _compute_mass_model(df: pd.DataFrame, is_signal: bool, fn: str):
#     """
#     Adds 'mass' and 'model' columns.
#     For backgrounds the code used to randomly assign mass labels and model; keep that behavior for reproducibility.
#     For signals, mass and model are parsed from filename.
#     """
#     # if not is_signal:
#     mass_label = np.array([200, 300, 400, 600, 800, 1000, 1200, 1400, 1600, 1800])
#     df["mass"] = np.random.choice(mass_label, size=len(df))
#     df["model"] = np.random.choice([True, False], size=len(df))
        
#     if YEAR in ("20161", "20162"):

#         df["type"] = fn[:-6]
#     else :
#         df["type"] = fn[:-5]

#     # else:
#     #     # replicate original filename parsing logic
#     #     if YEAR in ("20161", "20162"):
#     #         mass = fn[-10:-6]
#     #         lifetime = fn[-20:-14]
#     #     else:
#     #         mass = fn[-9:-5]
#     #         lifetime = fn[-19:-13]
#     #     df["mass"] = int(mass)
#     #     model_code = fn[8:10]
        
#     #     isLB = (model_code == "lb")
#     #     df["model"] = isLB
#     #     df["type"] = str(int(lifetime)) #make consistent w/ bkg
#     return df


def _predict_bdt_scores(df: pd.DataFrame):
    """
    Use global _WORKER_MODELS to evaluate the BDT on MODEL_FEATURES. -- not necessary? 
    Adds columns BDT_score, BDT_score_year, BDT_score_17p18, BDT_score_run2 -- temporary; 
    """
    global _WORKER_MODELS
    # prepare input; ensure the features exist
    for feat in MODEL_FEATURES:
        if feat not in df.columns:
            raise KeyError(f"Missing model feature: {feat}")

    X = df[MODEL_FEATURES].to_numpy(dtype=float)

    # official
    y_off = _WORKER_MODELS["official"].predict_proba(X)[:, 1]
    df["BDT_score"] = y_off.astype(float)

    # # additional models
    # df["BDT_score_17p18"] = _WORKER_MODELS["m17p18"].predict_proba(X)[:, 1].astype(float)
    # df["BDT_score_run2"] = _WORKER_MODELS["mrun2"].predict_proba(X)[:, 1].astype(float)

    return df


def _select_best_sv_per_event(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generalized SV selection:

    For each event:
        1) If any SV has ntracks >= 4:
            → among those, choose highest BDT
        2) Else if any SV has BDT >= 0.90:
            → among those, choose highest ntracks
        3) Else:
            → choose highest BDT

    Keeps exactly one SV per event.
    """

    if df.empty:
        return df

    df = df.copy()

    # -------------------------------------------------
    # Extract event identifier
    # -------------------------------------------------
    if isinstance(df.index, pd.MultiIndex):
        df["_event"] = df.index.get_level_values(0)
    elif "event" in df.columns:
        df["_event"] = df["event"]
    else:
        # no event structure → return unchanged
        return df

    df["_orig_index"] = df.index

    selected_indices = []

    # -------------------------------------------------
    # Process per event
    # -------------------------------------------------
    for evt, group in df.groupby("_event"):

        if len(group) == 1:
            selected_indices.append(group["_orig_index"].iloc[0])
            continue

        # Apply selection hierarchy

        # --- Rule 1: any ntracks >= 4, chose the SV w/ the highest BDT score
        good_tracks = group[group["ntracks"] >= 4]
        if len(good_tracks) > 0:
            best_row = good_tracks.loc[good_tracks["BDT_score"].idxmax()]
            selected_indices.append(best_row["_orig_index"])
            continue

        # --- Rule 2: any BDT >= 0.90, chose the SV w/ the most tracks 
        good_bdt = group[group["BDT_score"] >= 0.90]
        if len(good_bdt) > 0:
            best_row = good_bdt.loc[good_bdt["ntracks"].idxmax()]
            selected_indices.append(best_row["_orig_index"])
            continue

        # --- Rule 3: default highest BDT
        best_row = group.loc[group["BDT_score"].idxmax()]
        selected_indices.append(best_row["_orig_index"])

    # -------------------------------------------------
    # Keep only selected rows
    # -------------------------------------------------
    df = df.loc[selected_indices]

    # cleanup helper columns
    df = df.drop(columns=["_event", "_orig_index"], errors="ignore")

    return df

###############################################################################

def process_file(fn: str, bkg_type: str) -> pd.DataFrame:
    """Process a single ROOT file and return the filtered, filled DataFrame.
    """
    # local imports (safe inside worker)
    import numpy as np
    import pandas as pd
    import awkward as ak
    import uproot


    global YEAR, LUMI
    # open file
    #root_path = os.path.join(TMfndir, fn + ".root")
    root_path = os.path.join(fn + ".root")
    print(fn)
    try:
        f = uproot.open("root://pubxrootd.hep.wisc.edu" + root_path)
        t = f["mfvMovedTree101/t"] #101 for light jet, 011 for bjet
        #t = f["mfvMiniTree_Standard/t"]
    except Exception as e:
        print(f"ERROR opening root://cmsxrootd.hep.wisc.edu{root_path}: {e}", file=sys.stderr)
        return pd.DataFrame(columns=COLUMN_NAMES)

    # quick empty tree guard
    try:
        nevents = len(t["event"].array())
    except Exception:
        nevents = 0
    if nevents == 0:
        print(f"EMPTY TREE: {fn}")
        return pd.DataFrame(columns=COLUMN_NAMES)

    # read arrays into ak then to pandas
    #ak_arrays = t.arrays(filter_name=var_from_TMtree, cut="leading_leppt_inSV > 100", library="ak")
    
    ak_arrays = t.arrays(filter_name=var_from_TMtree, library="ak")
    df = ak.to_dataframe(ak_arrays)
    
    f.close() #close the file

    print("File has been opened and dataframe created")
    df = df[df["leading_leppt_inSV"] > 100] #make big cut before any other steps 
    #instead of big straight cut, do a reweighing procedure based on stopld M200 ctau10mm or 300um to remove MOST leptons < 100GeV, but keep some. 
    #lepton pT probably still should be reweighed when evaluating BDT uncertainty....yeah? 
    #df = _filter_lowpt(sig_leppt_histo, df)
    
    
    n_initial = len(df)

    print(f"{fn}: loaded {len(df)} SVs before cuts")
    # store number totals if you want (not critical here)
    # nsv_total = df.shape[0]

    #(combine all conditions into one mask)
    # base mask
    mask = np.ones(len(df), dtype=bool)

    # require leading_lepjet_pairdr > 0.4
    if "leading_lepjet_pairdr" in df.columns:
        mask &= (df["leading_lepjet_pairdr"] > 0.4).values
    # require lep is hltmatched and passes the offiline pT requirement 
    mask &= (df["leading_leppasstrigpt_inSV"] == 1).values
    mask &= (df["leading_lephltmatched_inSV"] == 1).values
    # |eta| < 2.4
    mask &= (df["leading_lepeta_inSV"].abs() < 2.4).values
    #mask &= (df["leading_leppt_inSV"] > 100).values
    # lepton ID condition
    cond_mu = (df["leading_leptype_inSV"] == 0) & (df["leading_lepID_inSV"] > 1)
    cond_el = (df["leading_leptype_inSV"] == 1) & (df["leading_lepID_inSV"] > 3)
    mask &= (cond_mu | cond_el).values
    
    # weight > 0 (WHY IS THIS HERE AGAIN?)
    #mask &= (df["weight"] > 0.0).values

    # apply isolation vectorized
    pass_reliso = _pass_reliso(df)
    mask &= pass_reliso
    
    # compute derived variables
    df = _compute_vars(df)

    #apply bs2derr, ntracks, bs2ddist(?) now 
    mask &= (df["rescale_bs2derr"] < 0.005).values
    mask &= (df["ntracks"] > 2).values 
    mask &= (df["bs2ddist"] < 2.0).values 
    mask &= (df["bs2ddist"] > 0.01).values

    # filter now
    df = df.loc[mask]
    n_after_cuts = len(df)
    #okay here 
    


    # fix naming
    # if "avgptnolep" in df.columns:
    #     df = df.rename(columns={"avgptnolep": "avgptnoleptk"})

    # set type/label/mass/model
    # if is_signal:
    #     # label 1
    #     df["label"] = 1
    #     df = _compute_mass_model(df, is_signal=True, fn=fn)
    #     # apply signal-specific load factor
    #     lf = GetSigLoadFactor(fn, t, LUMI, YEAR)
    # else:
    df["label"] = 0
    df["type"] = bkg_type
    #df = _compute_mass_model(df, is_signal=False, fn=fn)
    if (bkg_type.startswith("EGamma") or bkg_type.startswith("Single")) :
        lf = 1.0 
    else :
        lf = GetLoadFactor(bkg_type, LUMI, YEAR) #TODO FIX FOR TM
        
    # apply load factor to weight(s)
    df["weight"] = df["weight"] * lf #TODO FIX TM


    # handle inf/nan in model inputs -- do we need this?
    #df = _safe_replace_inf_nan(df, ["leading_lepnsigmadxy_rescaled_inSV", "rescale_bs2derr"])

    # ensure columns for BDT features exist
    # prepare MODEL_FEATURES mapping
    missing_features = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing_features:
        # if features missing, warn and skip bdt predictions for this file
        print(f"WARNING: missing features {missing_features} in file {fn}. Skipping BDT predictions for these rows.")
        df["BDT_score"] = np.nan
    else:
        # predict BDT scores using models loaded in worker
        df = _predict_bdt_scores(df)
    
    # now perform the SV selection logic (drop 3rd SVs, pick best of 2 SVs)
    df = _select_best_sv_per_event(df)
    n_final = len(df)

    # convert to normal columns and order them; if some columns missing fill with NaN
    for col in COLUMN_NAMES:
        if col not in df.columns:
            df[col] = np.nan

    # keep only necessary columns
    out_df = df.reset_index(drop=False)  # keep original index values with default columns if you want
    #not here
    
    # But original script used MultiIndex and relied on that; we will just return only the data columns
    out_df = out_df[COLUMN_NAMES]
    #if is_signal:
    print(f"{fn}: "
        f"initial={n_initial}, "
        f"after_cuts={n_after_cuts}, "
        f"final={n_final}")

    return out_df

###############################################################################
##Main 

def main():
    global N_WORKERS
    if N_WORKERS is None:
        N_WORKERS = os.cpu_count() or 1

    ###########################################################################################
    #prepare the signal to use to determine which events w/ low pt leptons are kept; do this here so I don't have to create the histo
    #for every sample 
    
    if TM_TYPE.endswith("10mm"):
        fn = 'mfv_stopld_tau010000um_M0200_%s'%YEAR
    else :
        fn = 'mfv_stopld_tau000300um_M0200_%s'%YEAR

    root_path = os.path.join(fndir_remote, fn + ".root")

    try:
        f = uproot.open(root_path)
        t = f["mfvMiniTree_Standard/t"]
        #t = f["mfvMiniTree_Standard/t"]
    except Exception as e:
        print(f"ERROR opening {root_path}: {e}", file=sys.stderr)
        return pd.DataFrame(columns=COLUMN_NAMES)

    # quick empty tree guard
    try:
        nevents = len(t["event"].array())
    except Exception:
        nevents = 0
    if nevents == 0:
        print(f"EMPTY TREE: {fn}")
        return pd.DataFrame(columns=COLUMN_NAMES)

    ak_arrays = t.arrays(filter_name=var_from_tree2, library="ak")
    df_sig = ak.to_dataframe(ak_arrays)
    
    f.close() #close the file
    
    bins = np.linspace(0, 500, 51)
    sig_leppt_histo, _ = np.histogram(df_sig["leading_leppt_inSV"], bins=bins, density=True)
    print("Sig leppt histo created...", sig_leppt_histo)
    
    ###########################################################################################
    # prepare file lists with year appended like original script
    #fn_b = TM_MC_10mm_2018


    tm_files = []
    for sample in FN_TM.values() :
        for f in sample["files"] :
            tm_files.append((f, sample["type"]) )
            
    # data_files = []
    # for sample in FN_TM_DATA.values() :
    #     for f in sample["files"] :
    #         data_files.append((f, sample["type"]) )
    
    
    #print(bkg_files)
    # missing_input_files = []


    # print(f"\nTotal missing signal files: {len(missing_input_files)}\n")

    # prepare tasks: list of tuples (fn, is_signal)
    #tasks = [(fn, True) for fn in signal_files] + [(fn, False) for fn in bkg_files]
    #tasks = [(fn, bkg_type) for fn in bkg_files]
    
    tasks = tm_files #rename

    total_tasks = len(tasks)
    print(total_tasks)

    # spawn pool with initializer to load models into each worker
    model_paths_for_workers = MODEL_PATHS  # as dict

    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=(model_paths_for_workers,)) as exe:
        futures = {exe.submit(process_file, fn, bkg_type): (fn, bkg_type) for (fn, bkg_type) in tasks}
        #futures = {exe.submit(process_file, sig_leppt_histo, fn, bkg_type): (fn, bkg_type) for (fn, bkg_type) in tasks}
        print("HI")
        failed_files = []
        #empty_bkg_files = []
        #empty_sig_files = []
        successful_files = []
        completed_files = set()
        
        # use tqdm to show progress
        for fut in tqdm(as_completed(futures), total=total_tasks, desc="Processing files"):
            fn, is_sig = futures[fut]
            # try:
            #     df_part = fut.result()
            #     if df_part is None or df_part.shape[0] == 0:
            #         continue
            #     results.append(df_part)
            # except Exception as e:
            #     print(f"ERROR processing {fn} (is_signal={is_sig}): {e}", file=sys.stderr)
            try:
                df_part = fut.result()
                # if is_sig:
                #     print(f"Completed signal file: {fn} (rows={df_part.shape[0]})")
                completed_files.add(fn)

                # if df_part is None or df_part.shape[0] == 0:
                #     if is_sig:
                #         empty_sig_files.append(fn)
                #     else :
                #         empty_bkg_files.append(fn)
                #     continue

                #results.append(df_part)
                results.append((fn, is_sig, df_part))

                successful_files.append(fn)

            except Exception as e:
                completed_files.add(fn)

                if STRICT_MODE:
                    print(f"\n STRICT MODE FAILURE while processing: {fn}")
                    raise RuntimeError(f"{fn} failed with error: {e}") from e
                else:
                    print(f"ERROR processing {fn}: {e}", file=sys.stderr)
                    failed_files.append(fn)

    expected_files = set(fn for fn, _ in tasks)
    missing_files = expected_files - completed_files
    
    if len(results) == 0:
        print("No data processed. Exiting.")
        return

    print("\n================ SUMMARY ================")
    print(f"Total tasks      : {total_tasks}")
    print(f"Processed files  : {len(successful_files)}")
    print(f"Successful files : {len(results)}")
    # print(f"Empty signal files : {len(empty_sig_files)}")
    # print(f"Empty bkg files :  {len(empty_bkg_files)}")
    print(f"Failed files     : {len(failed_files)}")
    
    if STRICT_MODE:
        if failed_files:
            raise RuntimeError(f"STRICT MODE: {len(failed_files)} files failed")

        if missing_files:
            raise RuntimeError(f"STRICT MODE: {len(missing_files)} files never completed")

    else:
        if failed_files:
            print("\nFailed files:")
            for f in failed_files:
                print("  ", f)

        if missing_files:
            print("\nMissing files:")
            for f in missing_files:
                print("  ", f)
                

    print("========================================\n")
    
    
    # concat results once
    dfs = [df for (_, _, df) in results]
    final_df = pd.concat(dfs, ignore_index=True, sort=False)
    final_df["type"] = final_df["type"].astype(str)
    #print(final_df["type"].unique())
    
    #debugging
    # for fn, is_sig, df_part in results:
    #     if is_sig:
    #         print(f"{fn}: {len(df_part)} rows in final list")
    #         print(df_part.columns)
    #final_df = pd.concat(results, ignore_index=True, sort=False)

    # reorder columns using COLUMN_NAMES (some may not exist; ensure they are)
    for col in COLUMN_NAMES:
        if col not in final_df.columns:
            final_df[col] = np.nan
    final_df = final_df[COLUMN_NAMES]

    print(final_df)
    #print(final_df.iloc[[0]])
    #print(final_df["type"].unique())

    # write csv
    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote output CSV to: {OUTPUT_CSV} (rows={len(final_df)})")


if __name__ == "__main__":
    main()
