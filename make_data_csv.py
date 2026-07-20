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
import uproot

# ML & metrics
from xgboost import XGBClassifier

# progress
from tqdm import tqdm

# local project imports
from parameterSet import *
from utilities import *

pd.set_option('display.max_columns', None)

###############################################################################
np.random.seed(42)
STRICT_MODE = True   # will throw error if a signal file is not found 

#units : pb^-1 
#YEAR = "2018"
#YEAR = "2017"
YEAR = "2016"
# YEAR = "20161"
# YEAR = "20162"

FN_DATA = list(fns_data)

# model files (adjust paths if you store models elsewhere)
MODEL_PATHS = {
    "official": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_1718.model", #this is V13
    #"m17p18": "bdt_output_test/bdt_V15_1mm_2017_2018.model",
    #"mrun2": "bdt_output_test/bdt_V15_1mm_Run2.model",
}

#final CSV output path
OUTPUT_CSV = "data100p_%s_notblind_wphotontrig_fullsellep1fbxsec3a_V15.csv"%YEAR

# features expected by the BDT (must be in same order used when training)
MODEL_FEATURES = ["pertk_bs2derr", "leading_leppt_inSV", "leading_lepnsigmadxy_rescaled_inSV",
                  "avgptnoleptk", "trackpairdravg"]

# final column order to write (check order?)
COLUMN_NAMES = ['weight', 'event', 'lumi', 'run',
                'ntracks', 'avgpt', 'leading_leppt_inSV', 'leading_leptype_inSV', 'leading_lepiso_inSV', 'leading_lepID_inSV',
                'leading_lepnsigmadxy_rescaled_inSV', 'leading_lepdxy_inSV', 'leading_lepdxyerr_inSV',
                'leading_lepeta_inSV', 'leading_lepphi_inSV', 'leading_lephltmatched_inSV', 'leading_leppasstrigpt_inSV', 'leading_lepjet_pairdr', "leading_jetpt_inSV", "avgptnoleptk",
                'bsbs2ddist', 'rescale_bs2derr', 'trackpairdravg',
                'costhtksjetsntkmombs', 'mTot', "nselele_inSV", "nselmu_inSV", "nbtags_loose", "nbtags_med", "nbtags_tight", "nbtks_loose", "nbtks_med", "nbtks_tight"
                'pass_reliso', 'pertk_bs2derr', 'nmlepavgpt', 'BDT_score', 'type', 'label']

# number of parallel workers; None => cpu_count()
N_WORKERS = None

###############################################################################

_WORKER_MODELS = {}

def _worker_init(model_paths: Dict[str, str]):
    """Initializer that runs in each worker process to load models into global dict."""
    global _WORKER_MODELS
    _WORKER_MODELS = {}
    # clf = XGBClassifier(n_jobs=1, random_state=42)
    
    for key, path in model_paths.items():
        clf = XGBClassifier(n_jobs=1, random_state=42)
        clf.load_model(path)
        _WORKER_MODELS[key] = clf
    # small RNG seed for reproducibility in each worker
    random.seed(42 + (os.getpid() % 1000))


###############################################################################
#Helper Functions 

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
    Add variables to dataframe: pertk_bs2derr, avgptnoleptk -> avgptnoleptk (rename), nmlepavgpt
    """
    # rename if necessary
    if "avgptnolep" in df.columns and "avgptnoleptk" not in df.columns:
        df = df.rename(columns={"avgptnolep": "avgptnoleptk"})

    # pertk_bs2derr = rescale_bs2derr * sqrt(ntracks)
    df["pertk_bs2derr"] = df["rescale_bs2derr"] * np.sqrt(df["ntracks"])

    # nmlepavgpt = (avgpt*ntracks - leading_leppt_inSV) / (ntracks-1)
    df["nmlepavgpt"] = (df["avgpt"] * df["ntracks"] - df["leading_leppt_inSV"]) / (df["ntracks"] - 1)
    return df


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

    # # year-specific mapping
    # if YEAR == "2018":
    #     df["BDT_score_year"] = _WORKER_MODELS["m2018"].predict_proba(X)[:, 1].astype(float)
    # elif YEAR == "2017":
    #     df["BDT_score_year"] = _WORKER_MODELS["m2017"].predict_proba(X)[:, 1].astype(float)
    # elif YEAR in ("20161", "20162"):
    #     df["BDT_score_year"] = _WORKER_MODELS["m2016"].predict_proba(X)[:, 1].astype(float)
    # else:
    #     # default to official if year unknown
    #     df["BDT_score_year"] = y_off.astype(float)

    # # additional models
    #df["BDT_score_17p18"] = _WORKER_MODELS["m17p18"].predict_proba(X)[:, 1].astype(float)
    #df["BDT_score_run2"] = _WORKER_MODELS["mrun2"].predict_proba(X)[:, 1].astype(float)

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

def write_bdt_friend_tree(
    df: pd.DataFrame,
    output_root: str,
    tree_name: str = "BDT",
    event_col: str = "event",
    run_col: str = None,
    lumi_col: str = None,
    score_col: str = "BDT_score",
    ntrack_col: str = "ntracks"
):
    """
    Create a ROOT friend tree storing the BDT score per event.

    Parameters
    ----------
    df : pd.DataFrame 
        Event-level dataframe after selection
    output_root : str
        Output ROOT filename
    tree_name : str
        Name of the tree inside the ROOT file
    event_col : str
        Event identifier column
    run_col : str, optional
        Run number column (recommended if available)
    lumi_col : str, optional
        Lumi section column (recommended if available)
    score_col : str
        Column containing the BDT score
    """

    # ----------------------------
    # 1. Validate columns
    # ----------------------------
    required = [event_col, score_col]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Missing required column: {col}")

    group_cols = [event_col]
    if run_col:
        group_cols.insert(0, run_col)
    if lumi_col:
        group_cols.insert(1 if run_col else 0, lumi_col)

    event_df = df[group_cols + [score_col] + [ntrack_col]].copy()
    
    # ----------------------------
    # 2. Convert to numpy arrays
    # ----------------------------
    out_dict = {}

    for col in group_cols:
        out_dict[col] = event_df[col].to_numpy()

    out_dict[score_col] = event_df[score_col].to_numpy(dtype=np.float32)
    out_dict[ntrack_col] = event_df[ntrack_col].to_numpy(dtype=np.float32)

    # ----------------------------
    # 4. Write ROOT file
    # ----------------------------
    OUTDIR = "bdt_friend_files/"
    with uproot.recreate(OUTDIR + output_root) as f:
        f[tree_name] = out_dict

    print(f" Wrote friend tree: {output_root}")
    print(f"   Entries: {len(event_df)}")


###############################################################################

def process_file(fn: str, is_signal: bool) -> pd.DataFrame:
    """Process a single ROOT file and return the filtered, filled DataFrame.
    """
    # local imports (safe inside worker)
    import numpy as np
    import pandas as pd
    import awkward as ak
    import uproot

    global YEAR
    
    # open file
    root_path = os.path.join(fndir_remote, fn + ".root")
    #root_path = os.path.join(fndir, fn + ".root")

    try:
        f = uproot.open(root_path)
        t = f["mfvMiniTree_Standard/t"]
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

    # read arrays into ak then to pandas
    #ak_arrays = t.arrays(filter_name=var_from_tree_updown, library="ak") #this has weights up/down
    ak_arrays = t.arrays(filter_name=var_from_tree2, library="ak")
    df = ak.to_dataframe(ak_arrays)
    n_initial = len(df)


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
    

    #for some reason the updated json not working? idk still have the bad LS so remove by hand 
    mask &= ( (df["run"] != 319337) & (df["lumi"] != 48) ).values #removes bad LS in 2018
    #FIXME ! FIXME ! FIXME ! 
    #mask &= (df["costhtksjetsntkmombs"] < 0).values
    
    # lepton ID condition
    cond_mu = (df["leading_leptype_inSV"] == 0) & (df["leading_lepID_inSV"] > 1)
    cond_el = (df["leading_leptype_inSV"] == 1) & (df["leading_lepID_inSV"] > 3)
    mask &= (cond_mu | cond_el).values
    
    # apply isolation vectorized
    pass_reliso = _pass_reliso(df)
    mask &= pass_reliso

    # filter now
    df = df.loc[mask]
    n_after_cuts = len(df)
    
    # compute derived variables
    df = _compute_vars(df)

    # fix naming
    if "avgptnolep" in df.columns:
        df = df.rename(columns={"avgptnolep": "avgptnoleptk"})

    df["type"] = fn[:-5] 
    df["label"] = 0

    # handle inf/nan in model inputs -- do we need this?
    #df = _safe_replace_inf_nan(df, ["leading_lepnsigmadxy_rescaled_inSV", "rescale_bs2derr"])

    # ensure columns for BDT features exist
    # prepare MODEL_FEATURES mapping
    missing_features = [f for f in MODEL_FEATURES if f not in df.columns]
    if missing_features:
        # if features missing, warn and skip bdt predictions for this file
        print(f"WARNING: missing features {missing_features} in file {fn}. Skipping BDT predictions for these rows.")
        # still continue but with NaN BDTs
        #for col in ["BDT_score", "BDT_score_year", "BDT_score_17p18", "BDT_score_run2"]:
            #df[col] = np.nan
        df["BDT_score"] = np.nan
    else:
        # predict BDT scores using models loaded in worker
        df = _predict_bdt_scores(df)

    # now perform the SV selection logic (pick the best SV)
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
        
    #now write the score to the friend tree : 
    #write_bdt_friend_tree(out_df, "bdt_%s.root"%fn, event_col="event", run_col="run", lumi_col="lumi", score_col="BDT_score")

    return out_df

###############################################################################
##Main 

def main():
    global N_WORKERS
    if N_WORKERS is None:
        N_WORKERS = os.cpu_count() or 1

    # prepare file lists with year appended like original script
    fn_d = [fn for fn in FN_DATA]
    data_files = fn_d
    
    # prepare tasks: list of tuples (fn, is_signal)
    tasks = [(fn, False) for fn in data_files]
    total_tasks = len(tasks)

    # spawn pool with initializer to load models into each worker
    model_paths_for_workers = MODEL_PATHS  # as dict

    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=(model_paths_for_workers,)) as exe:
        futures = {exe.submit(process_file, fn, is_signal): (fn, is_signal) for (fn, is_signal) in tasks}

        failed_files = []
        empty_data_files = []
        successful_files = []
        completed_files = set()
        
        # use tqdm to show progress
        for fut in tqdm(as_completed(futures), total=total_tasks, desc="Processing files"):
            fn, is_sig = futures[fut]

            try:
                df_part = fut.result()
                completed_files.add(fn)

                if df_part is None or df_part.shape[0] == 0:
                    empty_data_files.append(fn)
                    print("EMPTY DATA FILE FOUND : ", fn)
                    continue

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
    print(f"Empty data files : {len(empty_data_files)}")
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
    
    
    # concat results once;
    dfs = [df for (_, _, df) in results]
    final_df = pd.concat(dfs, ignore_index=True, sort=False)
    final_df["type"] = final_df["type"].astype(str)
    
    # # reorder columns using COLUMN_NAMES (some may not exist; ensure they are)
    for col in COLUMN_NAMES:
        if col not in final_df.columns:
            final_df[col] = np.nan
    final_df = final_df[COLUMN_NAMES]

    # write csv
    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote output CSV to: {OUTPUT_CSV} (rows={len(final_df)})")

    #print out results 
    inverted_costh = False
    
    if inverted_costh == True :
        print("INVERTING COSTH")
        x_df = final_df[(final_df["costhtksjetsntkmombs"] < 0)]
    else :
        x_df = final_df[(final_df["costhtksjetsntkmombs"] > 0)]


    #print("saving CSV without printout")
    print("CHANGING THE LOWER BOUND FROM 0.1 to 0.05")
    #print("OG LOWER BOUND 0.1")

    x_df_mu = x_df[(x_df["leading_leptype_inSV"] == 0)]
    x_df_ele = x_df[(x_df["leading_leptype_inSV"] == 1)]

    # official
    if inverted_costh:
        data_a_mu = x_df_mu[(x_df_mu["BDT_score"] >= 0.95) & (x_df_mu["ntracks"] > 4)]
        data_d_mu = x_df_mu[(x_df_mu["BDT_score"] >= 0.95) & (x_df_mu["ntracks"] == 4)]

        print("Mu Data in A : %f "%(data_a_mu.shape[0]))
        print(data_a_mu)
        print("Mu Data in D : %f "%(data_d_mu.shape[0]))
        
        data_mu_check = x_df_mu[(x_df_mu["bsbs2ddist"] < 0.19) & (x_df_mu["bsbs2ddist"] > 0.18)]
        print("CHECKING ODD BSBS2ddist : ", data_mu_check)
        #print(data_d_mu)

    data_b_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] > 4)]

    #data_b_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] > 4)]
    data_c_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.6) &  (x_df_mu["BDT_score"] >= 0.05) & (x_df_mu["ntracks"] > 4)]
    data_e_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] == 4)]
    data_f_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.6) &  (x_df_mu["BDT_score"] >= 0.05) & (x_df_mu["ntracks"] == 4)]

    data_g_mu = x_df_mu[(x_df_mu["BDT_score"] >= 0.95) & (x_df_mu["ntracks"] == 3)]
    data_h_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] == 3)]
    data_i_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.6) &  (x_df_mu["BDT_score"] >= 0.05) & (x_df_mu["ntracks"] == 3)]

    # print("data B : ")
    # print(data_b_mu)
    # print("data C : ")
    # print(data_c_mu)
    # print("data E : ")
    # print(data_e_mu)
    
    print("Mu Data in B ; %f, C : %f, ... E : %f, F : %f, G : %f, H : %f, I : %f  "%(data_b_mu.shape[0], data_c_mu.shape[0], data_e_mu.shape[0], data_f_mu.shape[0], data_g_mu.shape[0], data_h_mu.shape[0], data_i_mu.shape[0]))

    #official

    if inverted_costh:
        data_a_ele = x_df_ele[(x_df_ele["BDT_score"] >= 0.95) & (x_df_ele["ntracks"] > 4)]
        data_d_ele = x_df_ele[(x_df_ele["BDT_score"] >= 0.95) & (x_df_ele["ntracks"] == 4)]

        print("Ele Data in A : %f "%(data_a_ele.shape[0]))
        print("Ele Data in D : %f "%(data_d_ele.shape[0]))
        
    data_b_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.95)  &  (x_df_ele["BDT_score"] >= 0.6) & (x_df_ele["ntracks"] > 4)]
    data_c_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.6) &  (x_df_ele["BDT_score"] >= 0.05) & (x_df_ele["ntracks"] > 4)]
    data_e_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.95) &  (x_df_ele["BDT_score"] >= 0.6) & (x_df_ele["ntracks"] == 4)]
    data_f_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.6) &  (x_df_ele["BDT_score"] >= 0.05) & (x_df_ele["ntracks"] == 4)]

    data_g_ele = x_df_ele[(x_df_ele["BDT_score"] >= 0.95) &  (x_df_ele["ntracks"] == 3)]
    data_h_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.95)  &  (x_df_ele["BDT_score"] >= 0.6) & (x_df_ele["ntracks"] == 3)]
    data_i_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.6) &  (x_df_ele["BDT_score"] >= 0.05) & (x_df_ele["ntracks"] == 3)]

    print("Ele Data in B ; %f, C : %f, ... E : %f, F : %f, G : %f, H : %f, I : %f "%(data_b_ele.shape[0], data_c_ele.shape[0], data_e_ele.shape[0], data_f_ele.shape[0], data_g_ele.shape[0], data_h_ele.shape[0], data_i_ele.shape[0] ))


    print("COMB Data in B ; %f, C : %f, ...E : %f, F : %f, G : %f, H : %f, I : %f  "%(data_b_ele.shape[0]+data_b_mu.shape[0], data_c_ele.shape[0]+data_c_mu.shape[0], data_e_ele.shape[0]+data_e_mu.shape[0], data_f_ele.shape[0]+data_f_mu.shape[0], data_g_ele.shape[0]+data_g_mu.shape[0], data_h_ele.shape[0]+data_h_mu.shape[0], data_i_ele.shape[0]+data_i_mu.shape[0]))

    sysE = sqrt((data_e_mu.shape[0]) + (data_e_ele.shape[0]))
    sysE_m = sqrt((data_e_mu.shape[0]))
    sysE_e = sqrt((data_e_ele.shape[0]))


    pred = ((data_f_mu.shape[0] + data_f_ele.shape[0]) * (data_h_mu.shape[0] + data_h_ele.shape[0]))/(data_i_ele.shape[0] + data_i_mu.shape[0])
    pred_sys = pred * sqrt( ( 1/(data_f_mu.shape[0] + data_f_ele.shape[0]) + 1/(data_h_mu.shape[0] + data_h_ele.shape[0]) + 1/(data_i_ele.shape[0] + data_i_mu.shape[0])))

    pred_m = (data_f_mu.shape[0] * data_h_mu.shape[0])/(data_i_mu.shape[0])
    try : 
        pred_sys_m = pred_m * sqrt( ( 1/(data_f_mu.shape[0]) + 1/(data_h_mu.shape[0]) + 1/(data_i_mu.shape[0])))

    except :
        pred_sys_m = 0.00
        

    pred_e = (data_f_ele.shape[0] * data_h_ele.shape[0])/(data_i_ele.shape[0])
    try : 
        pred_sys_e = pred_e * sqrt( ( 1/(data_f_ele.shape[0]) + 1/(data_h_ele.shape[0]) + 1/(data_i_ele.shape[0]) ))
    except : 
        pred_sys_e = 0.00
        
    print("for the validation region")
    print("Obs +- Stat : %f +- %f"%( (data_e_mu.shape[0] + data_e_ele.shape[0]), sysE))
    print("Pred +- Stat : %f +- %f"% (pred, pred_sys))

    print("Mu Obs +- Stat : %f +- %f"%( (data_e_mu.shape[0]), sysE_m))
    print("Mu Pred +- Stat : %f +- %f"% (pred_m, pred_sys_m))


    print("Ele Obs +- Stat : %f +- %f"%( (data_e_ele.shape[0]), sysE_e))
    print("Ele Pred +- Stat : %f +- %f"% (pred_e, pred_sys_e))









if __name__ == "__main__":
    main()


# #copy of plots_after_training.py but to be run on data 

# import os
# import math
# import numpy as np
# from numpy import loadtxt, arange
# import pandas
# import seaborn as sns 
# from pylab import meshgrid,cm,imshow,contour,clabel,colorbar,axis,title,show


# from math import sqrt
# from math import log

# import sklearn
# from xgboost import XGBClassifier
# from sklearn.metrics import roc_curve, auc, classification_report, roc_auc_score, accuracy_score

# import matplotlib as mpl

# if os.environ.get('DISPLAY','') == '':
#     mpl.use('Agg')
# import matplotlib.pyplot as plt 

# from parameterSet import *
# from utilities import *
# from prettytable import PrettyTable 

# pandas.set_option('display.max_columns', None)
# #######################################################################################################

# bdt_model = XGBClassifier()

# bdt_model.load_model("bdtV13_ctau1_evalauc6_fullsellep1fbxsec_1718.model") #train  -> use officially 

# def _conditions(row):
#     # #electron isolation
#     if row["leading_leptype_inSV"] == 1 :
#         if abs(row["leading_lepeta_inSV"]) <= 1.479 :
#             if row["leading_lepiso_inSV"] < (0.0287 + 0.706/row["leading_leppt_inSV"]) :
#                 result = True
#             else : result = False 
#         else :
#             if row["leading_lepiso_inSV"] < (0.0445 + 0.963/row["leading_leppt_inSV"]) :
#                 result = True
#             else : result = False
            
#         #if it was true before, it'll be false now if the electron is in the overlap region. 
#         if (abs(row["leading_lepeta_inSV"]) < 1.566) and (abs(row["leading_lepeta_inSV"]) > 1.4442):
#             result = False
#     #muon isolation
#     else :
#         if row["leading_lepiso_inSV"] < 0.10:
#             result = True
#         else : result = False
#     return result 


# def _inverted_conditions(row):
#     #electron isolation
#     if row["leading_leptype_inSV"] == 1 :
#         if abs(row["leading_lepeta_inSV"]) <= 1.479 :
#             if row["leading_lepiso_inSV"] > (0.0287 + 0.706/row["leading_leppt_inSV"]) :
#                 result = True
#             else : result = False 
#         else :
#             if row["leading_lepiso_inSV"] > (0.0445 + 0.963/row["leading_leppt_inSV"]) :
#                 result = True
#             else : result = False
        
#     #muon isolation
#     else :
#         if row["leading_lepiso_inSV"] > 0.10:
#             result = True
#         else : result = False
#     return result 

# def compare_sv_in_event(evt_sv, sv_ntrk, sv_BDT, sv_leppT, dataframe):
#     #if same event, and subentries align, decide which one to drop 
#     # if BDT scores are the same, keep the one with the most tracks 
#     # if not, keep the higher BDT 
    
#     try :
#         prev_row = dataframe.loc[evt_sv[0], evt_sv[1]-1] #get the prev row 
#         prev_evt_sv = (evt_sv[0], evt_sv[1]-1)
#         prev_sv_ntrk = prev_row["ntracks"]
#         prev_sv_BDT = prev_row["BDT_score"]
#         prev_sv_leppT = prev_row["leading_leppt_inSV"]

#         #first : if both have at least 4 tracks -- favor the SV w/ larger BDT (lep pT should be correlated) 
#         if ((prev_sv_ntrk >= 4) & (sv_ntrk >= 4)) :
#             if (prev_sv_BDT > sv_BDT):
#                 to_drop = evt_sv
#             else :
#                 to_drop = prev_evt_sv #drop the prev track 

#         # # otherwise, if both have at least BDT >= 0.90, favor the SV w/ more tracks 
#         # if still they aren't high BDT go ahead and choose the higher BDT as last option 
#         # because : if BDT is less than 0.9x then regardless of ntrack it won't make it into the SR 
#         else :
#             if ((prev_sv_BDT >= 0.90) & (sv_BDT >= 0.90)) :
#                 if (prev_sv_ntrk > sv_ntrk):
#                     to_drop = evt_sv
#                 else :
#                     to_drop = prev_evt_sv 
#             else :
#                 if (prev_sv_BDT > sv_BDT):
#                     to_drop = evt_sv
#                 else :
#                     to_drop = prev_evt_sv

            
#     except KeyError:
#         #the previous entry doesn't exist after preselection; still return the previous entry --> it will be handled when dropping. 
#         to_drop = (evt_sv[0], evt_sv[1]-1)

#     return to_drop

# #new ^ replaces above
# def _select_best_sv_per_event(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     Generalized SV selection:

#     For each event:
#         1) If any SV has ntracks >= 4:
#             → among those, choose highest BDT
#         2) Else if any SV has BDT >= 0.90:
#             → among those, choose highest ntracks
#         3) Else:
#             → choose highest BDT

#     Keeps exactly one SV per event.
#     """

#     if df.empty:
#         return df

#     df = df.copy()

#     # -------------------------------------------------
#     # Extract event identifier
#     # -------------------------------------------------
#     if isinstance(df.index, pd.MultiIndex):
#         df["_event"] = df.index.get_level_values(0)
#     elif "event" in df.columns:
#         df["_event"] = df["event"]
#     else:
#         # no event structure → return unchanged
#         return df

#     df["_orig_index"] = df.index

#     selected_indices = []

#     # -------------------------------------------------
#     # Process per event
#     # -------------------------------------------------
#     for evt, group in df.groupby("_event"):

#         if len(group) == 1:
#             selected_indices.append(group["_orig_index"].iloc[0])
#             continue

#         # Apply selection hierarchy

#         # --- Rule 1: any ntracks >= 4, chose the SV w/ the highest BDT score
#         good_tracks = group[group["ntracks"] >= 4]
#         if len(good_tracks) > 0:
#             best_row = good_tracks.loc[good_tracks["BDT_score"].idxmax()]
#             selected_indices.append(best_row["_orig_index"])
#             continue

#         # --- Rule 2: any BDT >= 0.90, chose the SV w/ the most tracks 
#         good_bdt = group[group["BDT_score"] >= 0.90]
#         if len(good_bdt) > 0:
#             best_row = good_bdt.loc[good_bdt["ntracks"].idxmax()]
#             selected_indices.append(best_row["_orig_index"])
#             continue

#         # --- Rule 3: default highest BDT
#         best_row = group.loc[group["BDT_score"].idxmax()]
#         selected_indices.append(best_row["_orig_index"])

#     # -------------------------------------------------
#     # Keep only selected rows
#     # -------------------------------------------------
#     df = df.loc[selected_indices]

#     # cleanup helper columns
#     df = df.drop(columns=["_event", "_orig_index"], errors="ignore")

#     return df

# ###############################################################################

# #######################################################################################################
# inverted_costh = False
# data_evt_np = np.array([]).reshape(0,39)            
# for fn in fns_data:
#     print("Loading sample {}...".format(fn))
#     f = uproot.open(fndir+fn+'.root')
#     #f = uproot.open(fndir_remote+fn+'.root')

#     f = f["mfvMiniTree_Standard/t"]
#     if len(f['event'].array())==0:
#         print( "no events!!!")
#         continue
    
#     vars_df = ak.to_dataframe(f.arrays(filter_name=var_from_tree2, library="ak")) 
#     nsv_total = vars_df.shape[0]
#     evt_total = len(f['event'].array())

#     #filter dataframe 
#     #print("INVERTING COSTH") 
#     inverted_costh = False
#     vars_df = vars_df.query("costhtksjetsntkmombs > 0")
#     #if there is a jet, it should have dr greater than 0.4 away from lepton 
#     #print("INVERTING lep-jet dR")
#     vars_df = vars_df.query("leading_lepjet_pairdr > 0.4")
    
#     vars_df = vars_df.query("leading_leppasstrigpt_inSV == 1 & leading_lephltmatched_inSV == 1") #looking at the lepton that fired the trigger
#     vars_df = vars_df[ (vars_df["leading_lepeta_inSV"].abs() < 2.4) ]
#     vars_df = vars_df.query( " (leading_leptype_inSV == 0 & leading_lepID_inSV > 1) or (leading_leptype_inSV == 1 & leading_lepID_inSV == 4)" )

#     #vars_df = vars_df.query( "(leading_leptype_inSV == 1 & leading_lepID_inSV > 3)" )
#     vars_df["pass_reliso"] = vars_df.apply(_conditions, axis=1)
    
#     ##When want to invert isolation :: 
#     # print("INVERTING THE ISOLATION")
#     # vars_df["pass_reliso"] = vars_df.apply(_inverted_conditions, axis=1)



#     vars_df = vars_df.query("pass_reliso == True")
    
#     #double checking HEM 
#     # vars_test_df = vars_df.query("leading_leptype_inSV == 1 & leading_leppt_inSV > 30")
#     # vars_test_df = vars_test_df.query("leading_lepeta_inSV > -3.0 & leading_lepeta_inSV < -1.3 & leading_lepphi_inSV > -1.57 & leading_lepphi_inSV < -0.77")
#     # if (vars_test_df.shape[0] > 0):
#     #     print("HEM not applied")
        
        
#     #nsv_wlep = vars_bdf.shape[0]
#     #vars_df = vars_df.query("weight > 0.0")

#     #loadfactor = GetLoadFactor(fn, f, lumi, year)
#     #vars_bdf["weight"] *= loadfactor
#     mass_label = ["0200", "0300", "0400", "0600", "0800", "1000", "1200", "1400", "1600", "1800"]
#     #create randome array using above choices, length based on the pandas dataframe
#     mass = [random.choice(mass_label) for i in range(vars_df.shape[0])]
#     mass = [int(x) for x in mass]
#     vars_df["mass"] = mass 
#     #have lb as True, ld as False
#     model_label = [True, False]
#     model = [random.choice(model_label) for i in range(vars_df.shape[0])]
#     vars_df["model"] = model
#     # print(bdt_model.get_params)
#     vars_df["pertk_bs2derr"] = vars_df["rescale_bs2derr"]*(vars_df["ntracks"].pow(1./2))
#     vars_df["dravgmmax"] = 2*(vars_df["trackpairdravg"]*(vars_df["ntracks"]*(vars_df["ntracks"]-1)/2) - vars_df["trackpairdrmax"])/( (vars_df["ntracks"]- 2)*(vars_df["ntracks"]+1) )
#     vars_df["nmlepavgpt"] = (vars_df["avgpt"]*vars_df["ntracks"] - vars_df["leading_leppt_inSV"])/(vars_df["ntracks"]-1)
#     vars_df = vars_df.rename(columns={"avgptnolep": "avgptnoleptk"}) #whoops have to rename

#     #bdf_input = vars_df[["rescale_bs2derr", "leading_leppt_inSV", "tracktripmassmax", "leading_lepnsigmadxy_inSV", "trackpairdravg", "costhtksjetsntkmombs"]]
#     bdf_input = vars_df[["pertk_bs2derr", "leading_leppt_inSV", "leading_lepnsigmadxy_rescaled_inSV", "avgptnoleptk", "trackpairdravg"]] #using officially 
#     #bdf_input = vars_df[["pertk_bs2derr", "leading_leppt_inSV", "leading_lepnsigmadxy_rescaled_inSV", "trackpairdravg"]] #test
#     #bdf_input = vars_df[["leading_leppt_inSV", "leading_lepnsigmadxy_rescaled_inSV", "avgptnoleptk", "trackpairdravg"]] #test


#     y_pred_data = bdt_model.predict_proba(bdf_input)[ :, 1]
#     y_pred_data = y_pred_data.astype(float)
#     vars_df["BDT_score"] = y_pred_data
#     vars_df["type"] = fn[:-5] 
#     vars_df["label"] = 0

#     ######################################################################################################
   
#     # #just full out drop the 3rd SV in the event ... (not the best, but we can try something better later)
#     # try : 
#     #     array2_todrop = vars_df.loc[pd.IndexSlice[:, 2], :]
#     #     #print("found an event with 3 vertices")
#     #     vars_df.drop(array2_todrop, errors='ignore')
        
#     # except KeyError :
#     #     #print("no events found with 3 vertices")
#     #     # pass 
#     #     #gets all locations of the second SV in the event 
#     #     try : 
#     #         sv_2_bdf = vars_df.loc[pd.IndexSlice[:, 1], :]
#     #         #print("found an event with 2 vertices")
#     #         #only determine if need to drop SV if have events with 2 SV
#     #         sv_2_bdf["index_todrop"] = sv_2_bdf.apply(lambda row : compare_sv_in_event(row.name, row['ntracks'], row['BDT_score'], row["leading_leppt_inSV"], vars_df), axis=1)
#     #         #convert the new column to an array 
#     #         array_todrop = sv_2_bdf["index_todrop"].to_numpy()
        
#     #         new_vars_bdf = vars_df.drop(array_todrop, errors='ignore')
            
#     #     except KeyError :
#     #         #print("no events found with 2 vertices") 
#     #         new_vars_bdf = vars_df
#         # now perform the SV selection logic (pick the best SV)
#     new_vars_bdf = _select_best_sv_per_event(vars_df)
                        
#     evt_wlep = new_vars_bdf.shape[0]
#     #######################################################################################################

#     vars_np = new_vars_bdf.to_numpy()
#     data_evt_np = np.vstack([data_evt_np, vars_np])
#     #lepinSV.add_row([fn, nsv_total, nsv_wlep, evt_total, evt_wlep])

# column_names = ['weight', 'ntracks', 'avgpt', 'nselele_inSV', 'nselmu_inSV', 'leading_leppt_inSV', 'leading_leptype_inSV', 'leading_lepiso_inSV', 'leading_lepID_inSV', 
#                 'leading_lepnsigmadxy_inSV', 'leading_lepdxy_inSV', 'leading_lepdxyerr_inSV', 
#                 'leading_lepeta_inSV', 'leading_lepphi_inSV', 'leading_lephltmatched_inSV', 'leading_leppasstrigpt_inSV', 'leading_lepjet_pairdr', 'leading_jetpt_inSV', "avgptnoleptk",
#                 'nbtags_loose', 'nbtags_med', 'nbtags_tight', 'nbtks_loose', 'nbtks_med', 'nbtks_tight',
#                 'bsbs2ddist', 'rescale_bs2derr', 'trackpairdravg', 'trackpairdrmax',
#                 'costhtksjetsntkmombs', #'mTot',
#                 'pass_reliso', 'mass', 'model', 'pertk_bs2derr', 'dravgmmax', 'nmlepavgpt', 'BDT_score', 'type', 'label']


# x_df = pd.DataFrame(data_evt_np, columns = column_names)

# #next : only keep 20 percent (or whatever percent wanted)
# # prng = np.random.RandomState(42)
# # skiprows = lambda x : prng.choice([True,False], p=[1-0.5, 0.5])

# # x_df["skiprows"] = x_df.apply(skiprows, axis=1)
# # x_df = x_df.query("skiprows == False")
# # x_df = x_df.drop(columns=['skiprows'], axis=1)


# #keep blinded in SR region 
# #x_df_blind = x_df.drop(x_df[(x_df['BDT_score'] >= 0.974) & (x_df['ntracks'] > 3) & (x_df['leading_lepiso_inSV'] < 0.1)].index)

# #print(x_df)
# print("NOT SAVING TO CSV")
# #x_df.to_csv("data100p_162_notblind_wphotontrig_fullsellep1fbxsec3a.csv", sep=',', index=False) #using officially 
# #x_df.to_csv("data100p_16_notblind_wphotontrig_fullsellep1fbxsec3a_V15.csv", sep=',', index=False) #using officially; V15 -- keeping separate from above (just in case)
# #x_df.to_csv("data100p_run2_notblind_wphotontrig_fullsellep1fbxsec3a_V15_invcosth.csv", sep=',', index=False) #using officially; V15 -- keeping separate from above (just in case) inverted cos run2



# #print("saving CSV without printout")
# print("CHANGING THE LOWER BOUND FROM 0.1 to 0.05")
# #print("OG LOWER BOUND 0.1")

# x_df_mu = x_df[(x_df["leading_leptype_inSV"] == 0)]
# x_df_ele = x_df[(x_df["leading_leptype_inSV"] == 1)]

# # official
# if inverted_costh:
#     data_a_mu = x_df_mu[(x_df_mu["BDT_score"] >= 0.95) & (x_df_mu["ntracks"] > 4)]
#     data_d_mu = x_df_mu[(x_df_mu["BDT_score"] >= 0.95) & (x_df_mu["ntracks"] == 4)]

#     print("Mu Data in A : %f "%(data_a_mu.shape[0]))
#     #print(data_a_mu)
#     print("Mu Data in D : %f "%(data_d_mu.shape[0]))
#     #print(data_d_mu)

# data_b_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] > 4)]


# data_b_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] > 4)]
# data_c_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.6) &  (x_df_mu["BDT_score"] >= 0.05) & (x_df_mu["ntracks"] > 4)]
# data_e_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] == 4)]
# data_f_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.6) &  (x_df_mu["BDT_score"] >= 0.05) & (x_df_mu["ntracks"] == 4)]

# data_g_mu = x_df_mu[(x_df_mu["BDT_score"] >= 0.95) & (x_df_mu["ntracks"] == 3)]
# data_h_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.95) &  (x_df_mu["BDT_score"] >= 0.6) & (x_df_mu["ntracks"] == 3)]
# data_i_mu = x_df_mu[(x_df_mu["BDT_score"] < 0.6) &  (x_df_mu["BDT_score"] >= 0.05) & (x_df_mu["ntracks"] == 3)]


# print("Mu Data in B ; %f, C : %f, ... E : %f, F : %f, G : %f, H : %f, I : %f  "%(data_b_mu.shape[0], data_c_mu.shape[0], data_e_mu.shape[0], data_f_mu.shape[0], data_g_mu.shape[0], data_h_mu.shape[0], data_i_mu.shape[0]))

# #official

# if inverted_costh:
#     data_a_ele = x_df_ele[(x_df_ele["BDT_score"] >= 0.95) & (x_df_ele["ntracks"] > 4)]
#     data_d_ele = x_df_ele[(x_df_ele["BDT_score"] >= 0.95) & (x_df_ele["ntracks"] == 4)]

#     print("Ele Data in A : %f "%(data_a_ele.shape[0]))
#     print("Ele Data in D : %f "%(data_d_ele.shape[0]))
    
# data_b_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.95)  &  (x_df_ele["BDT_score"] >= 0.6) & (x_df_ele["ntracks"] > 4)]
# data_c_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.6) &  (x_df_ele["BDT_score"] >= 0.05) & (x_df_ele["ntracks"] > 4)]
# data_e_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.95) &  (x_df_ele["BDT_score"] >= 0.6) & (x_df_ele["ntracks"] == 4)]
# data_f_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.6) &  (x_df_ele["BDT_score"] >= 0.05) & (x_df_ele["ntracks"] == 4)]

# data_g_ele = x_df_ele[(x_df_ele["BDT_score"] >= 0.95) &  (x_df_ele["ntracks"] == 3)]
# data_h_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.95)  &  (x_df_ele["BDT_score"] >= 0.6) & (x_df_ele["ntracks"] == 3)]
# data_i_ele = x_df_ele[(x_df_ele["BDT_score"] < 0.6) &  (x_df_ele["BDT_score"] >= 0.05) & (x_df_ele["ntracks"] == 3)]

# print("Ele Data in B ; %f, C : %f, ... E : %f, F : %f, G : %f, H : %f, I : %f "%(data_b_ele.shape[0], data_c_ele.shape[0], data_e_ele.shape[0], data_f_ele.shape[0], data_g_ele.shape[0], data_h_ele.shape[0], data_i_ele.shape[0] ))


# print("COMB Data in B ; %f, C : %f, ...E : %f, F : %f, G : %f, H : %f, I : %f  "%(data_b_ele.shape[0]+data_b_mu.shape[0], data_c_ele.shape[0]+data_c_mu.shape[0], data_e_ele.shape[0]+data_e_mu.shape[0], data_f_ele.shape[0]+data_f_mu.shape[0], data_g_ele.shape[0]+data_g_mu.shape[0], data_h_ele.shape[0]+data_h_mu.shape[0], data_i_ele.shape[0]+data_i_mu.shape[0]))

# sysE = sqrt((data_e_mu.shape[0]) + (data_e_ele.shape[0]))
# sysE_m = sqrt((data_e_mu.shape[0]))
# sysE_e = sqrt((data_e_ele.shape[0]))


# pred = ((data_f_mu.shape[0] + data_f_ele.shape[0]) * (data_h_mu.shape[0] + data_h_ele.shape[0]))/(data_i_ele.shape[0] + data_i_mu.shape[0])
# pred_sys = pred * sqrt( ( 1/(data_f_mu.shape[0] + data_f_ele.shape[0]) + 1/(data_h_mu.shape[0] + data_h_ele.shape[0]) + 1/(data_i_ele.shape[0] + data_i_mu.shape[0])))

# pred_m = (data_f_mu.shape[0] * data_h_mu.shape[0])/(data_i_mu.shape[0])
# try : 
#     pred_sys_m = pred_m * sqrt( ( 1/(data_f_mu.shape[0]) + 1/(data_h_mu.shape[0]) + 1/(data_i_mu.shape[0])))

# except :
#     pred_sys_m = 0.00
    

# pred_e = (data_f_ele.shape[0] * data_h_ele.shape[0])/(data_i_ele.shape[0])
# try : 
#     pred_sys_e = pred_e * sqrt( ( 1/(data_f_ele.shape[0]) + 1/(data_h_ele.shape[0]) + 1/(data_i_ele.shape[0]) ))
# except : 
#     pred_sys_e = 0.00
    
# print("for the validation region")
# print("Obs +- Stat : %f +- %f"%( (data_e_mu.shape[0] + data_e_ele.shape[0]), sysE))
# print("Pred +- Stat : %f +- %f"% (pred, pred_sys))

# print("Mu Obs +- Stat : %f +- %f"%( (data_e_mu.shape[0]), sysE_m))
# print("Mu Pred +- Stat : %f +- %f"% (pred_m, pred_sys_m))


# print("Ele Obs +- Stat : %f +- %f"%( (data_e_ele.shape[0]), sysE_e))
# print("Ele Pred +- Stat : %f +- %f"% (pred_e, pred_sys_e))

##########################################################################################################
