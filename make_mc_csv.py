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
YEAR = "2018"
LUMI = 59823.0

# YEAR = "2017"
# LUMI = 41478.0

# YEAR = "20161"
# LUMI = 19664.0

# YEAR = "20162"
# LUMI = 16978.0
   
FN_SIG = list(fns_signal_ctau1 + fns_signal_ctau0p1 + fns_signal_ctau0p3 + fns_signal_ctau10 + fns_signal_ctau30)
#FN_SIG = list()

FN_BKG = list(fns_bkg)
#FN_BKG = list()
FN_QCD = list(fns_qcd)
#FN_QCD = list()
# model files (adjust paths if you store models elsewhere)
MODEL_PATHS = {
    "official": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_1718.model", #this is V13
    # "m2018": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2018.model",
    # "m2017": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2017.model",
    # "m2016": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2016.model",
    #"m17p18": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_2017p18.model",
    #"mrun2": "bdtV13_ctau1_evalauc6_fullsellep1fbxsec_run2.model",
    "m17p18": "bdt_output_test/bdt_V15_1mm_2017_2018.model",
    "mrun2": "bdt_output_test/bdt_V15_1mm_Run2.model",
}

#final CSV output path
OUTPUT_CSV = "dataframes/X_DF_using1mmBDT_%s_wphotontrig_sig1fb_fullsellep1fbxsec_testBDTs_parallel.csv"%YEAR

# features expected by the BDT (must be in same order used when training)
MODEL_FEATURES = ["pertk_bs2derr", "leading_leppt_inSV", "leading_lepnsigmadxy_rescaled_inSV",
                  "avgptnoleptk", "trackpairdravg"]

# final column order to write (check order?)
# COLUMN_NAMES = ['weight', 'event', 'lumi', 'run', 'weight_mutrigup', 'weight_mutrigdown', 'weight_eletrigup', 'weight_eletrigdown',  'weight_puup', 'weight_pudown', 'weight_muisoup', 'weight_muisodown', 
#                 'weight_murecoup', 'weight_murecodown', 'weight_elerecoup', 'weight_elerecodown', 'weight_muidup', 'weight_muiddown', 'weight_eleidup', 'weight_eleiddown',
#                 'ntracks', 'avgpt', 'leading_leppt_inSV', 'leading_leptype_inSV', 'leading_lepiso_inSV', 'leading_lepID_inSV',
#                 'leading_lepnsigmadxy_rescaled_inSV', 'leading_lepdxy_inSV', 'leading_lepdxyerr_inSV',
#                 'leading_lepeta_inSV', 'leading_lepphi_inSV', 'leading_lephltmatched_inSV', 'leading_leppasstrigpt_inSV', 'leading_lepjet_pairdr', "leading_jetpt_inSV", "avgptnoleptk",
#                 'bsbs2ddist', 'rescale_bs2derr', 'trackpairdravg',
#                 'costhtksjetsntkmombs',
#                 'pass_reliso', 'mass', 'model', 'pertk_bs2derr', 'nmlepavgpt', 'BDT_score', 'BDT_score_17p18', 'BDT_score_run2', 'type', 'label']

#weight og before applying load factor 
COLUMN_NAMES = ['weight', 'weight_og', 'event', 'lumi', 'run',
                'ntracks', 'avgpt', 'leading_leppt_inSV', 'leading_leptype_inSV', 'leading_lepiso_inSV', 'leading_lepID_inSV',
                'leading_lepnsigmadxy_rescaled_inSV', 'leading_lepdxy_inSV', 'leading_lepdxyerr_inSV',
                'leading_lepeta_inSV', 'leading_lepphi_inSV', 'leading_lephltmatched_inSV', 'leading_leppasstrigpt_inSV', 'leading_lepjet_pairdr', "leading_jetpt_inSV", "avgptnoleptk",
                'bsbs2ddist', 'rescale_bs2derr', 'trackpairdravg',
                'costhtksjetsntkmombs', 'mTot',
                'pass_reliso', 'mass', 'model', 'pertk_bs2derr', 'nmlepavgpt', 'BDT_score', 'BDT_score_17p18', 'BDT_score_run2', 'type', 'label']


#'BDT_score_year', 'BDT_score_17p18', 'BDT_score_run2',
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


def _compute_mass_model(df: pd.DataFrame, is_signal: bool, fn: str):
    """
    Adds 'mass' and 'model' columns.
    For backgrounds the code used to randomly assign mass labels and model; keep that behavior for reproducibility.
    For signals, mass and model are parsed from filename.
    """
    if not is_signal:
        mass_label = np.array([200, 300, 400, 600, 800, 1000, 1200, 1400, 1600, 1800])
        df["mass"] = np.random.choice(mass_label, size=len(df))
        df["model"] = np.random.choice([True, False], size=len(df))
            
        if YEAR in ("20161", "20162"):

            df["type"] = fn[:-6]
        else :
            df["type"] = fn[:-5]

    else:
        # replicate original filename parsing logic
        if YEAR in ("20161", "20162"):
            mass = fn[-10:-6]
            lifetime = fn[-20:-14]
        else:
            mass = fn[-9:-5]
            lifetime = fn[-19:-13]
        df["mass"] = int(mass)
        model_code = fn[8:10]
        
        isLB = (model_code == "lb")
        df["model"] = isLB
        df["type"] = str(int(lifetime)) #make consistent w/ bkg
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
    df["BDT_score_17p18"] = _WORKER_MODELS["m17p18"].predict_proba(X)[:, 1].astype(float)
    df["BDT_score_run2"] = _WORKER_MODELS["mrun2"].predict_proba(X)[:, 1].astype(float)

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
    ntrack_col: str = "ntracks",
    costh_col: str = 'costhtksjetsntkmombs',
    weight_col: str = "weight_og",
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

    # # ----------------------------
    # # 2. Ensure one row per event
    # # ----------------------------
    # # If already unique, this is cheap
    # if df.duplicated(subset=group_cols).any():
    #     # Take the max BDT score per event (or change logic if needed)
    #     event_df = (
    #         df.groupby(group_cols, as_index=False)[score_col]
    #           .max()
    #     )
    # else:
    #     event_df = df[group_cols + [score_col]].copy()
    event_df = df[group_cols + [score_col] + [ntrack_col] + [costh_col] + [weight_col]].copy()
    # ----------------------------
    # 2. Convert to numpy arrays
    # ----------------------------
    out_dict = {}

    for col in group_cols:
        out_dict[col] = event_df[col].to_numpy()

    out_dict[score_col] = event_df[score_col].to_numpy(dtype=np.float32)
    out_dict[ntrack_col] = event_df[ntrack_col].to_numpy(dtype=np.float32)
    out_dict[costh_col] = event_df[costh_col].to_numpy(dtype=np.float32)
    out_dict[weight_col] = event_df[weight_col].to_numpy(dtype=np.float32)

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

    #print(f"--> START processing: {fn} (signal={is_signal})")

    global YEAR, LUMI
    # open file
    if is_signal:
        root_path = os.path.join(fndir_remote, fn + ".root")
        #root_path = os.path.join(fndir, fn + ".root")
    else:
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
    # lepton ID condition
    cond_mu = (df["leading_leptype_inSV"] == 0) & (df["leading_lepID_inSV"] > 1)
    cond_el = (df["leading_leptype_inSV"] == 1) & (df["leading_lepID_inSV"] > 3)
    mask &= (cond_mu | cond_el).values
    
    # weight > 0 (WHY IS THIS HERE AGAIN?)
    #mask &= (df["weight"] > 0.0).values

    # apply isolation vectorized
    pass_reliso = _pass_reliso(df)
    mask &= pass_reliso
    
    
    # filter now
    df = df.loc[mask]
    n_after_cuts = len(df)
    #okay here 
    
    # compute derived variables
    df = _compute_vars(df)

    # fix naming
    if "avgptnolep" in df.columns:
        df = df.rename(columns={"avgptnolep": "avgptnoleptk"})

    # set type/label/mass/model
    if is_signal:
        # label 1
        df["label"] = 1
        df = _compute_mass_model(df, is_signal=True, fn=fn)
        # apply signal-specific load factor
        lf = GetSigLoadFactor(fn, t, LUMI, YEAR)
        
        # apply load factor to weight(s) -- just for sig
        df["weight_og"] = df["weight"]
        df["weight"] = df["weight"] * lf
        
        # df["weight_mutrigup"] = df["weight_mutrigup"] * lf
        # df["weight_mutrigdown"] = df["weight_mutrigdown"] * lf
        # df["weight_eletrigup"] = df["weight_eletrigup"] * lf
        # df["weight_eletrigdown"] = df["weight_eletrigdown"] * lf
        # df["weight_puup"] = df["weight_puup"] * lf
        # df["weight_pudown"] = df["weight_pudown"] * lf
        # df["weight_muidup"] = df["weight_muidup"] * lf
        # df["weight_muiddown"] = df["weight_muiddown"] * lf
        # df["weight_eleidup"] = df["weight_eleidup"] * lf
        # df["weight_eleiddown"] = df["weight_eleiddown"] * lf
        # df["weight_muisoup"] = df["weight_muisoup"] * lf
        # df["weight_muisodown"] = df["weight_muisodown"] * lf
        # df["weight_murecoup"] = df["weight_murecoup"] * lf
        # df["weight_murecodown"] = df["weight_murecodown"] * lf
        # df["weight_elerecoup"] = df["weight_elerecoup"] * lf
        # df["weight_elerecodown"] = df["weight_elerecodown"] * lf
        
    else:
        df["label"] = 0
        df = _compute_mass_model(df, is_signal=False, fn=fn)
        lf = GetLoadFactor(fn, LUMI, YEAR)
        df["weight_og"] = df["weight"]
        df["weight"] = df["weight"] * lf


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
    #print(df)
    # convert to normal columns and order them; if some columns missing fill with NaN
    for col in COLUMN_NAMES:
        if col not in df.columns:
            df[col] = np.nan

    # keep only necessary columns
    out_df = df.reset_index(drop=False)  # keep original index values with default columns if you want
    #not here
    
    # But original script used MultiIndex and relied on that; we will just return only the data columns
    out_df = out_df[COLUMN_NAMES]
    if is_signal:
        print(f"{fn}: "
            f"initial={n_initial}, "
            f"after_cuts={n_after_cuts}, "
            f"final={n_final}")
        
    #now write the score to the friend tree : 
    #the weight column has the load factor also applied. 
    write_bdt_friend_tree(out_df, "bdt_%s.root"%fn, event_col="event", run_col="run", lumi_col="lumi", score_col="BDT_score", costh_col='costhtksjetsntkmombs', weight_col="weight_og")

    return out_df

###############################################################################
##Main 

def main():
    global N_WORKERS
    if N_WORKERS is None:
        N_WORKERS = os.cpu_count() or 1

    # prepare file lists with year appended like original script
    fn_s = [fn + YEAR for fn in FN_SIG]
    fn_b = [fn + YEAR for fn in FN_BKG]
    fn_q = [fn + YEAR for fn in FN_QCD]

    signal_files = fn_s
    bkg_files = fn_b + fn_q

    # prepare tasks: list of tuples (fn, is_signal)
    tasks = [(fn, True) for fn in signal_files] + [(fn, False) for fn in bkg_files]
    total_tasks = len(tasks)

    # spawn pool with initializer to load models into each worker
    model_paths_for_workers = MODEL_PATHS  # as dict

    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_worker_init, initargs=(model_paths_for_workers,)) as exe:
        futures = {exe.submit(process_file, fn, is_signal): (fn, is_signal) for (fn, is_signal) in tasks}

        failed_files = []
        empty_bkg_files = []
        empty_sig_files = []
        successful_files = []
        completed_files = set()
        
        # use tqdm to show progress
        for fut in tqdm(as_completed(futures), total=total_tasks, desc="Processing files"):
            fn, is_sig = futures[fut]

            try:
                df_part = fut.result()
                if is_sig:
                    print(f"Completed signal file: {fn} (rows={df_part.shape[0]})")
                completed_files.add(fn)

                if df_part is None or df_part.shape[0] == 0:
                    if is_sig:
                        empty_sig_files.append(fn)
                    else :
                        empty_bkg_files.append(fn)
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
    print(f"Empty signal files : {len(empty_sig_files)}")
    print(f"Empty bkg files :  {len(empty_bkg_files)}")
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

    print(final_df)

    # write csv
    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"Wrote output CSV to: {OUTPUT_CSV} (rows={len(final_df)})")


if __name__ == "__main__":
    main()
