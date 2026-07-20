import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, auc, roc_curve

from xgboost import XGBClassifier


############################################################
# configuration
############################################################

class Config:

    output_tag = "kfold_val_2017p18_V15" #"kfold_val_Run2_V15" #"kfold_val_2017p18_V15"
    debug = True
    n_splits = 5
    label = "201718_V15" #"201718_V15" #"Run2_V15" #"2017_V13"
    #outdir = "kfold_val_Run2v15"
    
cfg = Config()


#debug print helper 
def dprint(cfg, *args):

    if cfg.debug:
        print(*args)
        
############################################################
# weight logic (same as training script)
############################################################

def apply_training_weights(y_train, weights_train, leptype_train):

    weights_train = weights_train.copy()

    dprint(cfg, "\nApplying training weight modifications")

    # ----------------------------------------
    # Equalize SVwmu vs SVwele background
    # ----------------------------------------

    sv0 = weights_train[(y_train == 0) & (leptype_train == 0)].sum()
    sv1 = weights_train[(y_train == 0) & (leptype_train == 1)].sum()

    dprint(cfg, "Before SV weight balance")
    dprint(cfg, "SVwmu:", sv0)
    dprint(cfg, "SVwele:", sv1)

    leptype_weights_train = (sv0, sv1)

    for i in range(len(leptype_weights_train)):

        mask = (y_train == 0) & (leptype_train == i)

        if leptype_weights_train[i] > 0:
            scale = max(leptype_weights_train) / leptype_weights_train[i]
            weights_train[mask] *= scale

    dprint(cfg, "After SV weight balance")
    dprint(cfg, "SVwmu:", weights_train[(y_train == 0) & (leptype_train == 0)].sum())
    dprint(cfg, "SVwele:", weights_train[(y_train == 0) & (leptype_train == 1)].sum())

    # ----------------------------------------
    # Equalize signal and background
    # ----------------------------------------

    sum_bkg = weights_train[y_train == 0].sum()
    sum_sig = weights_train[y_train == 1].sum()

    dprint(cfg, "Before normalization:", (sum_bkg, sum_sig))

    if sum_sig > 0:
        weights_train[y_train == 1] *= sum_bkg / sum_sig

    dprint(cfg, "After normalization")
    dprint(cfg, "Signal:", weights_train[y_train == 1].sum())
    dprint(cfg, "Background:", weights_train[y_train == 0].sum())

    return weights_train

############################################################
# load data 
############################################################

def load_data():

    #just the training set 
    df = pd.read_pickle("training_dataframe_%s.pkl"%cfg.label)

    features = [
        "pertk_bs2derr",
        "leading_leppt_inSV",
        "leading_lepnsigmadxy_rescaled_inSV",
        "avgptnoleptk",
        "trackpairdravg",
    ]

    X = df[features].astype(float)
    Y = df["label"].astype(int) #ie the target 

    weights = df["weight"].astype(float)
    leptype = df["leading_leptype_inSV"].astype(int)

    return X, Y, weights, leptype


############################################################
# main KFold study
############################################################

def run_kfold():

    X, Y, weights, leptype = load_data()

    skf = StratifiedKFold(
        n_splits=cfg.n_splits,
        shuffle=True,
        random_state=42,
    )

    tprs = []
    aucs = []
    
    signal_fold_scores = []
    signal_fold_weights = []

    bkg_fold_scores = []
    bkg_fold_weights = []
    
    roc_fig, roc_ax = plt.subplots()

    mean_fpr = np.linspace(0,1,100)    

    for i,(train_idx,test_idx) in enumerate(skf.split(X,Y)):

        print(f"\nFold {i}")

        X_train = X.iloc[train_idx]
        X_test  = X.iloc[test_idx]

        Y_train = Y.iloc[train_idx]
        Y_test  = Y.iloc[test_idx]

        w_train = weights.iloc[train_idx].copy()
        w_test  = weights.iloc[test_idx].copy()

        lep_train = leptype.iloc[train_idx].copy()
        #lep_test  = leptype.iloc[test_idx].copy()

        # apply training weight logic
        w_train = apply_training_weights(Y_train,w_train,lep_train)
        #w_test  = apply_training_weights(Y_test,w_test,lep_test)

        if cfg.debug:

            print("Train weights:")
            print(" signal:", w_train[Y_train==1].sum())
            print(" bkg   :", w_train[Y_train==0].sum())

        ####################################################
        # train model
        ####################################################
        #same parameters 
        bdt = XGBClassifier(
            objective="binary:logistic", 
            eta = 0.3, 
            max_depth = 6, 
            alpha = 2, 
            random_state=42, 
            eval_metric="auc" 
        )

        bdt.fit(
            X_train,
            Y_train,
            sample_weight=w_train
        )

        train_scores = bdt.predict_proba(X_train)[:,1]
        test_scores  = bdt.predict_proba(X_test)[:,1]

        signal_fold_scores.append(test_scores[Y_test == 1])
        signal_fold_weights.append(w_test[Y_test == 1])

        bkg_fold_scores.append(test_scores[Y_test == 0])
        bkg_fold_weights.append(w_test[Y_test == 0])
        ####################################################
        # score distribution
        ####################################################

        plt.figure()

        bins = 50
        high_low = (0,1)

        plt.hist(
            train_scores[Y_train==1],
            bins=bins,
            range=high_low,
            density=True,
            alpha=0.5,
            color="r",
            label="S train",
            weights=w_train[Y_train==1]
        )

        plt.hist(
            train_scores[Y_train==0],
            bins=bins,
            range=high_low,
            density=True,
            alpha=0.5,
            color="b",
            label="B train",
            weights=w_train[Y_train==0]
        )

        hist,bins = np.histogram(
            test_scores[Y_test==1],
            bins=bins,
            range=high_low,
            density=True,
            weights=w_test[Y_test==1]
        )

        center = (bins[:-1]+bins[1:])/2
        #err = np.sqrt(hist)/np.sqrt(len(test_scores[Y_test==1]))
        scale = len(test_scores[Y_test == 1])/sum(hist)
        err = np.sqrt(hist * scale)/scale
        
        plt.errorbar(center,hist,err,fmt="o",c="r",ms=3,label="S test")

        hist,bins = np.histogram(
            test_scores[Y_test==0],
            bins=bins,
            range=high_low,
            density=True,
            weights=w_test[Y_test==0]
        )

        #err = np.sqrt(hist)/np.sqrt(len(test_scores[Y_test==0]))
        center = (bins[:-1]+bins[1:])/2
        scale = len(test_scores[Y_test == 0])/sum(hist)
        err = np.sqrt(hist * scale)/scale
        
        plt.errorbar(center,hist,err,fmt="o",c="b",ms=3,label="B test")

        plt.yscale("log")
        plt.xlabel("BDT score")
        plt.ylabel("Arbitrary units")
        plt.legend()

        plt.savefig(f"{cfg.output_tag}_Score_fold{i}.pdf")
        plt.close()

        # ####################################################
        # # ROC fold
        # ####################################################

        plt.figure()

        RocCurveDisplay.from_estimator(
            bdt,
            X_test,
            Y_test.values,
            name=f"ROC Fold {i}"
        )

        plt.savefig(f"{cfg.output_tag}_ROC_fold{i}.pdf")
        plt.close()

        # ####################################################
        # # PR fold
        # ####################################################

        plt.figure()

        PrecisionRecallDisplay.from_estimator(
            bdt,
            X_test,
            Y_test.values,
            name=f"PR Fold {i}",
            plot_chance_level=True
        )

        plt.savefig(f"{cfg.output_tag}_PR_fold{i}.pdf")
        plt.close()

        ####################################################
        # store ROC
        ####################################################

        y_score = bdt.predict_proba(X_test)[:,1]

        fpr, tpr, _ = roc_curve(Y_test, y_score, sample_weight=w_test)

        fold_auc = auc(fpr, tpr)

        # draw individual fold ROC
        roc_ax.plot(fpr, tpr, lw=1, alpha=0.3, label=f"Fold {i} (AUC={fold_auc:.3f})")

        # store for mean ROC
        interp_tpr = np.interp(mean_fpr, fpr, tpr)
        interp_tpr[0] = 0.0

        tprs.append(interp_tpr)
        aucs.append(fold_auc)

    ########################################################
    # mean ROC
    ########################################################
    print("Number of stored folds:", len(tprs))
    
    mean_tpr = np.mean(tprs,axis=0)
    mean_tpr[-1]=1

    mean_auc = auc(mean_fpr,mean_tpr)
    std_auc = np.std(aucs)

    roc_ax.plot(
        mean_fpr,
        mean_tpr,
        color="b",
        lw=2,
        label=f"Mean ROC (AUC={mean_auc:.3f} ± {std_auc:.3f})"
    )

    std_tpr = np.std(tprs,axis=0)

    roc_ax.fill_between(
        mean_fpr,
        np.maximum(mean_tpr-std_tpr,0),
        np.minimum(mean_tpr+std_tpr,1),
        alpha=0.2,
        color="grey",
        label = r"$\pm$ 1 std. dev."
    )

    #ax.plot([0,1],[0,1],"--",color="black")

    roc_ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Mean ROC (Stratified KFold)"
    )

    roc_ax.legend(loc="lower right")

    roc_fig.savefig(f"{cfg.output_tag}_ROC_stratifiedKfold.pdf")
    plt.close(roc_fig)

    ########################################################
    # Signal and Bkg Score Distributions for each Fold Overlayed
    ########################################################

    # -------------------
    #       Signal 
    # -------------------
    plt.figure()

    bins = 50
    high_low = (0,1)

    for i in range(len(signal_fold_scores)):

        plt.hist(
            signal_fold_scores[i],
            bins=bins,
            range=high_low,
            density=True,
            histtype="step",
            linewidth=1.5,
            weights=signal_fold_weights[i],
            label=f"Fold {i}"
        )

    plt.xlabel("BDT score")
    plt.ylabel("Arbitrary units")
    plt.title("Signal Score Distribution Across Folds")

    plt.legend()
    plt.yscale("log")

    plt.savefig(f"{cfg.output_tag}_SignalScoreOverlay.pdf")
    plt.close()


    # -------------------
    #       BKG 
    # -------------------
    plt.figure()

    for i in range(len(bkg_fold_scores)):

        plt.hist(
            bkg_fold_scores[i],
            bins=bins,
            range=high_low,
            density=True,
            histtype="step",
            linewidth=1.5,
            weights=bkg_fold_weights[i],
            label=f"Fold {i}"
        )

    plt.xlabel("BDT score")
    plt.ylabel("Arbitrary units")
    plt.title("Background Score Distribution Across Folds")

    plt.legend()
    plt.yscale("log")

    plt.savefig(f"{cfg.output_tag}_BkgScoreOverlay.pdf")
    plt.close()
############################################################

if __name__ == "__main__":
    run_kfold()
