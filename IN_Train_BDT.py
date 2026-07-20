import os
import numpy as np
import pandas
from math import sqrt
from math import log
import psutil

#SciKit for Decision Trees 
import sklearn
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_curve, auc, roc_auc_score, accuracy_score, RocCurveDisplay, PrecisionRecallDisplay, f1_score, precision_score, recall_score
from sklearn import svm 
from sklearn.model_selection import cross_val_score  

from xgboost import XGBClassifier
from xgboost import plot_importance
import xgboost as xgb

from sklearn.ensemble import GradientBoostingClassifier
from hep_ml import uboost, gradientboosting as ugb, losses

#matplotlib
import matplotlib as mpl
if os.environ.get('DISPLAY','') == '':
    mpl.use('Agg')
import matplotlib.pyplot as plt 

#helper files
from parameterSet import *
from utilities import *
    
#for debugging purposes 
pd.set_option("display.max_columns", None)

########################################################################################################

CONFIG = {

    # versioning
    "tag": "V15_avgptcut", #V15 OFFICIAL; V15_avgptcut -> placing cut on avgptmlep before training. 
    "years": ["20161", "20162", "2017", "2018"],
    "label": "Run2_V15", #201718_V15; #Run2_V15
    "ctau": "1mm",

    # output
    "outdir": "bdt_output_test",

    # training
    "test_size": 0.25,
    #"random_state": 42,
    "random_state": 30,

    # BDT parameters
    "bdt_params": {
        "objective": "binary:logistic",
        "eta": 0.3,
        "max_depth": 6,
        "eval_metric": "auc",
        "early_stopping_rounds": 50,
        #"random_state": 42,
        "random_state": 30,
    },

    #print statements 
    "debug": True,
    
    #for kfold validation studies
    "save_training_dataset": False,

}

#debug print helper 
def dprint(cfg, *args):

    if cfg["debug"]:
        print(*args)
        

def get_cpu_ram_usage():
    process = psutil.Process(os.getpid())
    ram_usage = process.memory_info().rss / 1024**2  # Convert to MB
    cpu_percent = psutil.cpu_percent(interval=None)
    print(f"System RAM used by script: {ram_usage:.2f} MB")
    print(f"Current System CPU Load: {cpu_percent}%")

     
def make_output_paths(cfg):

    tag = cfg["tag"]
    year = "_".join(cfg["years"])
    if year == "20161_20162_2017_2018" :
        year = "Run2"
    ctau = cfg["ctau"]

    base = cfg["outdir"]
    os.makedirs(base, exist_ok=True)

    return {
        "model": f"{base}/bdt_{tag}_{ctau}_{year}.model",
        
        "importance_gain": f"{base}/importance_gain_{tag}_{year}.png",
        "importance_weight": f"{base}/importance_weight_{tag}_{year}.png",
        "importance_cover": f"{base}/importance_cover_{tag}_{year}.png",
        
        "score_plot": f"{base}/Score_BDT_XGBoost_{ctau}_{tag}_{year}.png",
        "score_plot_noweight": f"{base}/Score_BDT_XGBoost_{ctau}_{tag}_{year}_noweight.png",
        "score_plot_pdf": f"{base}/Score_BDT_XGBoost_{ctau}_{tag}_{year}.pdf",
        "score_plot_noweight_pdf": f"{base}/Score_BDT_XGBoost_{ctau}_{tag}_{year}_noweight.pdf",
            
    }
    
    
def load_data(cfg):

    years = cfg["years"]

    full_data = []
    full_qcd = []

    total_nevt_sig = 0
    total_nevt_bkg = 0
    full_sum_ratio = 0

    for year in years:

        data, nevt_sig, nevt_bkg, sum_ratio, qcd = importData(year, True, maxsigevt=200000)

        pos_weight = nevt_bkg / nevt_sig
        print(f"Year {year}: Signal {nevt_sig}, Bkg {nevt_bkg}, weight {pos_weight}")

        full_sum_ratio += sum_ratio
        full_data.append(data)
        full_qcd.append(qcd)

        total_nevt_sig += nevt_sig
        total_nevt_bkg += nevt_bkg

    full_data = pd.concat(full_data)
    full_qcd = pd.concat(full_qcd)

    return full_data, full_qcd, total_nevt_sig, total_nevt_bkg


def prepare_features(full_data, full_qcd):

    features = [
        "pertk_bs2derr",
        "leading_leppt_inSV",
        "leading_lepnsigmadxy_rescaled_inSV",
        "avgptnoleptk",
        "trackpairdravg",
    ]

    data = pd.DataFrame(full_data, columns=features)
    qcd_data = pd.DataFrame(full_qcd, columns=features)
    
    data = data.astype(float)
    qcd_data = qcd_data.astype(float)
    
    target = full_data["label"].astype(int)
    weights = full_data["weight"].astype(float)

    mass = full_data["mass"].astype(int)
    ntracks = full_data["ntracks"].astype(int)
    leptype = full_data["leading_leptype_inSV"].astype(int)

    qcd_target = full_qcd["label"].astype(int)
    qcd_weights = full_qcd["weight"].astype(float)

    return data, target, weights, mass, ntracks, leptype, qcd_data, qcd_target, qcd_weights


def apply_training_weights(cfg, y_train, weights_train, leptype_train):

    dprint(cfg, "\nApplying training weight modifications")

    # ----------------------------------------
    # Equalize SVwmu vs SVwele background
    # ----------------------------------------

    leptype_weights_train = ( (weights_train[y_train == 0])[leptype_train == 0].sum(), 
                              (weights_train[y_train == 0])[leptype_train == 1].sum()
                            )

    dprint(cfg, "Before SV weight balance")
    dprint(cfg, "SVwmu:", (weights_train[y_train == 0])[leptype_train == 0].sum())
    dprint(cfg, "SVwele:", (weights_train[y_train == 0])[leptype_train == 1].sum())

    for i in range(len(leptype_weights_train)):
        weights_train[y_train == 0] = np.where(leptype_train[y_train == 0] == i, max(leptype_weights_train) / leptype_weights_train[i] * weights_train[y_train == 0], weights_train[y_train == 0])

    dprint(cfg, "After SV weight balance")
    dprint(cfg, "SVwmu:", (weights_train[y_train == 0])[leptype_train == 0].sum())
    dprint(cfg, "SVwele:", (weights_train[y_train == 0])[leptype_train == 1].sum())

    # ----------------------------------------
    # Equalize signal and background weights
    # ----------------------------------------

    class_weights_train = (
        weights_train[y_train == 0].sum(),
        weights_train[y_train == 1].sum()
    )

    dprint(cfg, "Class weights before normalization:", class_weights_train)

    for i in range(len(class_weights_train)):

        weights_train[y_train == i] *= (
            max(class_weights_train) / class_weights_train[i]
        )

    dprint(cfg, "After normalization")
    dprint(cfg, "Signal weight sum:", weights_train[y_train == 1].sum())
    dprint(cfg, "Background weight sum:", weights_train[y_train == 0].sum())

    return weights_train

def split_dataset(cfg, data, target, weights, mass, ntracks, leptype):

    X_train, X_test, y_train, y_test, weights_train, weights_test, \
    mass_train, mass_test, ntracks_train, ntracks_test, leptype_train, leptype_test = train_test_split(
        data,
        target,
        weights,
        mass,
        ntracks,
        leptype,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=mass,
    )

    return (
        X_train,
        X_test,
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        weights_train.reset_index(drop=True),
        weights_test.reset_index(drop=True),
        mass_train.reset_index(drop=True),
        mass_test.reset_index(drop=True),
        ntracks_train.reset_index(drop=True),
        ntracks_test.reset_index(drop=True),
        leptype_train.reset_index(drop=True),
        leptype_test.reset_index(drop=True),
    )
    
    
def train_bdt(cfg, X_train, y_train, weights_train, X_test, y_test):

    params = cfg["bdt_params"]

    bdt = XGBClassifier(**params)

    bdt.fit(
        X_train,
        y_train.values,
        sample_weight=weights_train.values,
        eval_set=[(X_test, y_test)],
    )

    return bdt

    
    
def save_feature_importance(bdt, paths):

    plt.rcParams["figure.figsize"] = (10, 5) #14, 7 
    plot_importance(bdt, importance_type="gain")
    plt.tight_layout()
    plt.savefig(paths["importance_gain"])
    plt.clf()
    
    plot_importance(bdt, importance_type="weight")
    plt.tight_layout()
    plt.savefig(paths["importance_weight"])
    plt.clf()

    plot_importance(bdt, importance_type="cover")
    plt.tight_layout()
    plt.savefig(paths["importance_cover"])
    plt.clf()
    
    
#comapare train test 
def compare_train_test(
    y_pred_train, y_train, y_pred, y_test, qcd_pred, y_qcd, high_low=(0,1), 
    bins=50,xlabel="", ylabel="Arbitrary units", title="", 
    weights_train=np.array([]), weights_test=np.array([]), weights_qcd=np.array([]), 
    density=True):
    
    if weights_train.size != 0:
        weights_train_signal = weights_train[y_train == 1]
        weights_train_background = weights_train[y_train == 0]
    else:
        weights_train_signal = None
        weights_train_background = None
        weights_qcd = None
        
    #reset rcParams to default
    plt.style.use('default')    
    
    plt.hist(y_pred_train[y_train == 1],
                 color='r', alpha=0.5, range=high_low, bins=bins,
                 histtype='stepfilled', density=density,
                 label='S (train)', weights=weights_train_signal) # alpha is transparancy
    plt.hist(y_pred_train[y_train == 0],
                 color='b', alpha=0.5, range=high_low, bins=bins,
                 histtype='stepfilled', density=density,
                 label='B (train)', weights=weights_train_background)
        
    
    if weights_test.size != 0:
        weights_test_signal = weights_test[y_test == 1]
        weights_test_background = weights_test[y_test == 0]
        weights_qcd = weights_qcd[y_qcd == 0]
        
    else:
        weights_test_signal = None
        weights_test_background = None
        weights_qcd = None
        
    
    hist, bins = np.histogram(y_pred[y_test == 1],
                                  bins=bins, range=high_low, density=density, weights=weights_test_signal)
    
    scale = len(y_pred[y_test == 1])/sum(hist)
    err = np.sqrt(hist * scale)/scale 
    center = (bins[:-1] + bins[1:]) / 2    
    plt.errorbar(center, hist, err, fmt='o', c='r', ms= 3, label='S (test)')


    hist, bins = np.histogram(y_pred[y_test == 0],
                                  bins=bins, range=high_low, density=density, weights=weights_test_background)
    
    scale = len(y_pred[y_test == 0])/sum(hist)
    err = np.sqrt(hist * scale)/scale 
    center = (bins[:-1] + bins[1:]) / 2
    plt.errorbar(center, hist, err, fmt='o', c='b', ms = 3, label='B (test)')

    # when want qcd
    hist, bins = np.histogram(qcd_pred[y_qcd == 0],
                                  bins=bins, range=high_low, density=density, weights=weights_qcd)

    scale = len(qcd_pred[y_qcd == 0])/sum(hist)
    err = np.sqrt(hist * scale)/scale 
    center = (bins[:-1] + bins[1:]) / 2
    plt.errorbar(center, hist, err, fmt='o', c='k', ms = 3, label='QCD (test)')
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.yscale('log')
    plt.legend(loc='best')
    
    
def make_bdt_score_plots(
        cfg,
        paths,
        bdt,
        X_train,
        y_train,
        X_test,
        y_test,
        qcd_data,
        qcd_target,
        weights_train,
        weights_test,
        qcd_weights):

    dprint(cfg, "Generating BDT score plots")

    #decisions ie scores 
    train_decisions = bdt.predict_proba(X_train)[:,1]
    test_decisions = bdt.predict_proba(X_test)[:,1]
    qcd_decisions = bdt.predict_proba(qcd_data)[:,1]

    auc_train = roc_auc_score(y_train, train_decisions, sample_weight=weights_train)
    auc_test = roc_auc_score(y_test, test_decisions, sample_weight=weights_test)

    dprint(cfg, f"AUC train: {auc_train}")
    dprint(cfg, f"AUC test : {auc_test}")

    # weighted plot
    compare_train_test(
        train_decisions,
        y_train,
        test_decisions,
        y_test,
        qcd_decisions,
        qcd_target,
        xlabel="XGBoost score",
        title="BDT Score",
        weights_train=weights_train.values,
        weights_test=weights_test.values,
        weights_qcd=qcd_weights.values
    )

    plt.savefig(paths["score_plot"])
    plt.savefig(paths["score_plot_pdf"], bbox_inches='tight')
    plt.clf()

    # unweighted plot
    compare_train_test(
        train_decisions,
        y_train,
        test_decisions,
        y_test,
        qcd_decisions,
        qcd_target,
        xlabel="XGBoost score",
        title="BDT Score (no weights)",
        weights_train=np.array([]),
        weights_test=np.array([]),
        weights_qcd=np.array([])
    )

    plt.savefig(paths["score_plot_noweight"])
    plt.savefig(paths["score_plot_pdf"], bbox_inches='tight')
    plt.clf()
    
########################################################################################################

def main():
    
    #setup
    cfg = CONFIG
    paths = make_output_paths(cfg)

    #load data 
    #TODO : check and see if was already saved; then use it instead of loading again
    full_data, full_qcd, total_sig, total_bkg = load_data(cfg)

    #prepare features 
    data, target, weights, mass, ntracks, leptype, qcd_data, qcd_target, qcd_weights = prepare_features(full_data, full_qcd)

    #save the dataset for running kFold validation 
    if cfg["save_training_dataset"]:
        training_df = pd.DataFrame( {
            "pertk_bs2derr": data["pertk_bs2derr"],
            "leading_leppt_inSV": data["leading_leppt_inSV"],
            "leading_lepnsigmadxy_rescaled_inSV": data["leading_lepnsigmadxy_rescaled_inSV"],
            "avgptnoleptk": data["avgptnoleptk"],
            "trackpairdravg": data["trackpairdravg"],
            "label": target,
            "weight": weights,
            "leading_leptype_inSV": leptype,
        }) 
        label = cfg["label"]
        training_df.to_pickle(f"training_dataframe_{label}.pkl")
        
    #split the dataset into train / test; necessary to split also the weights, leptype (ntracks?)
    (
        X_train,
        X_test,
        y_train,
        y_test,
        weights_train,
        weights_test,
        mass_train,
        mass_test,
        ntracks_train,
        ntracks_test,
        leptype_train,
        leptype_test,
    ) = split_dataset(cfg, data, target, weights, mass, ntracks, leptype)
       
    
    #an optional print statement 
    dprint(cfg, "X_train shape:", X_train.shape)
    dprint(cfg, "X_test shape:", X_test.shape)
    dprint(cfg, "Signal fraction train:", np.mean(y_train))
    dprint(cfg, "Signal fraction test:", np.mean(y_test))

    #equalizing the weights before training the bdt due to imbalances 
    equal_weights_train = apply_training_weights(
        cfg,
        y_train,
        weights_train.copy(),
        leptype_train.copy(),
    )
    
    # get_cpu_ram_usage()
    
    #train the bdt and save the model, plots 
    bdt = train_bdt(cfg, X_train, y_train, equal_weights_train, X_test, y_test)

    # get_cpu_ram_usage()
    
    # bdt.save_model(paths["model"])
    # save_feature_importance(bdt, paths)
    
    # #save plots! 
    # make_bdt_score_plots(
    #     cfg,
    #     paths,
    #     bdt,
    #     X_train,
    #     y_train,
    #     X_test,
    #     y_test,
    #     qcd_data,
    #     qcd_target,
    #     equal_weights_train,
    #     weights_test,
    #     qcd_weights)
        
    print("Training finished!")
    
if __name__ == "__main__":
    main()