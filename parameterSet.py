import glob

#for training //21
var_from_tree = ["weight", "ntracks", "avgpt", "avgptnolep", "rescale_bs2derr", "bsbs2ddist", "trackpairdravg", "trackpairdrmax",
                 "leading_jetpt_inSV", "leading_lepjet_pairdr", "leading_leppt_inSV", "leading_lepiso_inSV", "leading_lepdxy_inSV", 
                 "leading_lepdxyerr_inSV", "leading_lepnsigmadxy_rescaled_inSV", "leading_lepID_inSV", "leading_leptype_inSV",
                 "leading_lepeta_inSV", "leading_lepphi_inSV", "leading_lephltmatched_inSV", "leading_leppasstrigpt_inSV"]

#for filling csv
var_from_tree2 = ["weight", "ntracks", "avgpt", "avgptnolep", "rescale_bs2derr", "bsbs2ddist", "trackpairdravg", "trackpairdrmax",
                  "costhtksjetsntkmombs", "event", "run", "lumi",
                 "leading_jetpt_inSV", "leading_lepjet_pairdr", "leading_leppt_inSV", "leading_lepiso_inSV", "leading_lepdxy_inSV", 
                 "leading_lepdxyerr_inSV", "leading_lepnsigmadxy_rescaled_inSV", "leading_lepID_inSV", "leading_leptype_inSV", "leading_lepeta_inSV", "leading_lepphi_inSV",
                 "leading_lephltmatched_inSV", 'leading_leppasstrigpt_inSV', "nselele_inSV", "nselmu_inSV", "nbtags_loose", "nbtags_med", "nbtags_tight", "nbtks_loose", "nbtks_med", "nbtks_tight", "mTot"]#, "mTot"]

var_from_tree_updown = ["weight", "event", "run", "lumi", "weight_mutrigup", "weight_mutrigdown", "weight_eletrigup", "weight_eletrigdown",  "weight_puup", "weight_pudown", 
                      "weight_muisoup", "weight_muisodown", "weight_murecoup", "weight_murecodown", "weight_elerecoup", "weight_elerecodown", "weight_muidup", "weight_muiddown", "weight_eleidup", "weight_eleiddown",
                      "ntracks", "avgpt", "avgptnolep", "rescale_bs2derr", "bsbs2ddist", "trackpairdravg", "leading_jetpt_inSV",
                      "costhtksjetsntkmombs", "leading_lepjet_pairdr", "leading_leppt_inSV", "leading_lepiso_inSV", "leading_lepdxy_inSV", 
                      "leading_lepdxyerr_inSV", "leading_lepnsigmadxy_rescaled_inSV", "leading_lepID_inSV", "leading_leptype_inSV", "leading_lepeta_inSV", "leading_lepphi_inSV",
                      "leading_lephltmatched_inSV", 'leading_leppasstrigpt_inSV']


#used for TM ntuples 
var_from_TMtree = ["weight", "v_ntracks", "avgptnolep", "v_rescale_bs2derr", "trackpairdravg", "leading_jetlep_pairdr", 
                 "leading_leppt_inSV", "leading_lepiso_inSV", "leading_lepdxy_inSV", 
                 "leading_lepdxyerr_inSV", "leading_lepnsigmadxy_inSV", "leading_lepID_inSV", "leading_leptype_inSV", "leading_lepeta_inSV", "leading_lepphi_inSV",
                 "leading_lephltmatched_inSV", 'leading_leppasstrigpt_inSV', 'v_rescale_x', 'v_rescale_y',
                 "tmw_movedist2d", "tmw_movedist3d", "tmw_jetsumpt", "tmw_jeteledR", "tmw_jetmudR"]



isUL = True
fndir = "/afs/hep.wisc.edu/home/acwarden/crabdirs/MiniTree_ULV15Lepm/"
fndir_remote = "/nfs_scratch/acwarden/Lepton_Histos_MiniTrees/MiniTreeULV15/"
fndirsig_remote = "/nfs_scratch/acwarden/Lepton_Histos_MiniTrees/MiniTreeULV15_genmatchsignal/"

TMfndir = "//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002235/0000/"

fns_data = [
    'SingleMuon20161B',
    'SingleMuon20161C',
    'SingleMuon20161D',
    'SingleMuon20161E',
    'SingleMuon20161F',
    'SingleElectron20161B2',
    'SingleElectron20161C',
    'SingleElectron20161D',
    'SingleElectron20161E',
    'SingleElectron20161F',
    'SinglePhoton20161B', 
    'SinglePhoton20161C',
    'SinglePhoton20161D',
    'SinglePhoton20161E',
    'SinglePhoton20161F',
    
    'SingleMuon20162F',
    'SingleMuon20162G',
    'SingleMuon20162H',
    'SingleElectron20162F',
    'SingleElectron20162G',
    'SingleElectron20162H', 
    'SinglePhoton20162F',
    'SinglePhoton20162G',
    'SinglePhoton20162H', 

    'SingleElectron2017B',
    'SingleElectron2017C',
    'SingleElectron2017D',
    'SingleElectron2017E',
    'SingleElectron2017F',
    'SinglePhoton2017B',
    'SinglePhoton2017C', 
    'SinglePhoton2017D',
    'SinglePhoton2017E',
    'SinglePhoton2017F',
    'SingleMuon2017B',
    'SingleMuon2017C',
    'SingleMuon2017D',
    'SingleMuon2017E',
    'SingleMuon2017F',
    
    'SingleMuon2018A',
    'SingleMuon2018B',
    'SingleMuon2018C',
    'SingleMuon2018D',
    'EGamma2018A',
    'EGamma2018B',
    'EGamma2018C',
    'EGamma2018D'
]
#bkg files to train over 
fns_bkg = [
    'wjetstolnu_0j_',
    'wjetstolnu_1j_',
    'wjetstolnu_2j_',
    'dyjetstollM10_', 
    'dyjetstollM50_', 
    'ttbar_lep_',
    'ttbar_semilep_',
    'ttbar_had_',
    'ww_', 
    'wz_', 
    'zz_'
]


#or also - what you don't train on but want to test 
fns_qcd = [
    'qcdmupt15_', 
    'qcdempt015_', 
    'qcdempt020_', 
    'qcdempt030_', 
    'qcdempt050_', 
    'qcdempt080_', 
    'qcdempt120_', 
    'qcdempt170_', 
    'qcdbctoept015_', 
    'qcdbctoept020_', 
    'qcdbctoept030_', 
    #'qcdbctoept080_', 
    'qcdbctoept170_', 
    'qcdbctoept250_',   
]

fns_signal_ctau0p1 = [
    "mfv_stoplb_tau000100um_M0200_",
    "mfv_stoplb_tau000100um_M0300_",
    "mfv_stoplb_tau000100um_M0400_",
    "mfv_stoplb_tau000100um_M0600_", 
    "mfv_stoplb_tau000100um_M0800_",
    "mfv_stoplb_tau000100um_M1000_",
    "mfv_stoplb_tau000100um_M1200_",
    "mfv_stoplb_tau000100um_M1400_",
    "mfv_stoplb_tau000100um_M1600_",
    "mfv_stoplb_tau000100um_M1800_",
    "mfv_stoplb_tau000100um_M2000_",    
    "mfv_stoplb_tau000100um_M2200_",
    "mfv_stopld_tau000100um_M0200_",
    "mfv_stopld_tau000100um_M0300_",
    "mfv_stopld_tau000100um_M0400_",
    "mfv_stopld_tau000100um_M0600_",
    "mfv_stopld_tau000100um_M0800_",
    "mfv_stopld_tau000100um_M1000_",
    "mfv_stopld_tau000100um_M1200_",
    "mfv_stopld_tau000100um_M1400_",
    "mfv_stopld_tau000100um_M1600_",
    "mfv_stopld_tau000100um_M1800_",
    "mfv_stopld_tau000100um_M2000_",
    "mfv_stopld_tau000100um_M2200_"

]

fns_signal_ctau0p3 = [
    "mfv_stoplb_tau000300um_M0200_",
    "mfv_stoplb_tau000300um_M0300_",
    "mfv_stoplb_tau000300um_M0400_",
    "mfv_stoplb_tau000300um_M0600_",
    "mfv_stoplb_tau000300um_M0800_",
    "mfv_stoplb_tau000300um_M1000_",
    "mfv_stoplb_tau000300um_M1200_",
    "mfv_stoplb_tau000300um_M1400_",
    "mfv_stoplb_tau000300um_M1600_",
    "mfv_stoplb_tau000300um_M1800_",
    "mfv_stoplb_tau000300um_M2000_",    
    "mfv_stoplb_tau000300um_M2200_",
    "mfv_stopld_tau000300um_M0200_",
    "mfv_stopld_tau000300um_M0300_",
    "mfv_stopld_tau000300um_M0400_",
    "mfv_stopld_tau000300um_M0600_",
    "mfv_stopld_tau000300um_M0800_",
    "mfv_stopld_tau000300um_M1000_",
    "mfv_stopld_tau000300um_M1200_",
    "mfv_stopld_tau000300um_M1400_",
    "mfv_stopld_tau000300um_M1600_",
    "mfv_stopld_tau000300um_M1800_",
    "mfv_stopld_tau000300um_M2000_",
    "mfv_stopld_tau000300um_M2200_"
]

fns_signal_ctau1 = [
    "mfv_stoplb_tau001000um_M0200_",
    "mfv_stoplb_tau001000um_M0300_",
    "mfv_stoplb_tau001000um_M0400_",
    "mfv_stoplb_tau001000um_M0600_",
    "mfv_stoplb_tau001000um_M0800_",
    "mfv_stoplb_tau001000um_M1000_",
    "mfv_stoplb_tau001000um_M1200_",
    "mfv_stoplb_tau001000um_M1400_",
    "mfv_stoplb_tau001000um_M1600_",
    "mfv_stoplb_tau001000um_M1800_",
    "mfv_stoplb_tau001000um_M2000_",    
    "mfv_stoplb_tau001000um_M2200_",
    "mfv_stopld_tau001000um_M0200_",
    "mfv_stopld_tau001000um_M0300_",
    "mfv_stopld_tau001000um_M0400_",
    "mfv_stopld_tau001000um_M0600_",
    "mfv_stopld_tau001000um_M0800_",
    "mfv_stopld_tau001000um_M1000_",
    "mfv_stopld_tau001000um_M1200_",
    "mfv_stopld_tau001000um_M1400_",
    "mfv_stopld_tau001000um_M1600_",
    "mfv_stopld_tau001000um_M1800_",
    "mfv_stopld_tau001000um_M2000_",
    "mfv_stopld_tau001000um_M2200_"
]

fns_signal_M200 = [

    "mfv_stoplb_tau000100um_M0200_",
    "mfv_stopld_tau000100um_M0200_",
    "mfv_stoplb_tau000300um_M0200_",
    "mfv_stopld_tau000300um_M0200_",
    "mfv_stoplb_tau001000um_M0200_",
    "mfv_stopld_tau001000um_M0200_",
    "mfv_stoplb_tau010000um_M0200_",
    "mfv_stopld_tau010000um_M0200_",
    "mfv_stoplb_tau030000um_M0200_",
    "mfv_stopld_tau030000um_M0200_",
]

fns_signal_ctau10 = [
    "mfv_stoplb_tau010000um_M0200_",
    "mfv_stoplb_tau010000um_M0300_",
    "mfv_stoplb_tau010000um_M0400_",
    "mfv_stoplb_tau010000um_M0600_",
    "mfv_stoplb_tau010000um_M0800_",
    "mfv_stoplb_tau010000um_M1000_",
    "mfv_stoplb_tau010000um_M1200_",
    "mfv_stoplb_tau010000um_M1400_",
    "mfv_stoplb_tau010000um_M1600_",
    "mfv_stoplb_tau010000um_M1800_",
    "mfv_stoplb_tau010000um_M2000_",    
    "mfv_stoplb_tau010000um_M2200_",
    "mfv_stopld_tau010000um_M0200_",
    "mfv_stopld_tau010000um_M0300_",
    "mfv_stopld_tau010000um_M0400_",
    "mfv_stopld_tau010000um_M0600_",
    "mfv_stopld_tau010000um_M0800_",
    "mfv_stopld_tau010000um_M1000_",
    "mfv_stopld_tau010000um_M1200_",
    "mfv_stopld_tau010000um_M1400_",
    "mfv_stopld_tau010000um_M1600_",
    "mfv_stopld_tau010000um_M1800_",
    "mfv_stopld_tau010000um_M2000_",
    "mfv_stopld_tau010000um_M2200_"
]

fns_signal_ctau30 = [
    "mfv_stoplb_tau030000um_M0200_",
    "mfv_stoplb_tau030000um_M0300_",
    "mfv_stoplb_tau030000um_M0400_",
    "mfv_stoplb_tau030000um_M0600_",
    "mfv_stoplb_tau030000um_M0800_",
    "mfv_stoplb_tau030000um_M1000_",
    "mfv_stoplb_tau030000um_M1200_",
    "mfv_stoplb_tau030000um_M1400_",
    "mfv_stoplb_tau030000um_M1600_",
    "mfv_stoplb_tau030000um_M1800_",
    "mfv_stoplb_tau030000um_M2000_",    
    "mfv_stoplb_tau030000um_M2200_",
    "mfv_stopld_tau030000um_M0200_",
    "mfv_stopld_tau030000um_M0300_",
    "mfv_stopld_tau030000um_M0400_",
    "mfv_stopld_tau030000um_M0600_",
    "mfv_stopld_tau030000um_M0800_",
    "mfv_stopld_tau030000um_M1000_",
    "mfv_stopld_tau030000um_M1200_",
    "mfv_stopld_tau030000um_M1400_",
    "mfv_stopld_tau030000um_M1600_",
    "mfv_stopld_tau030000um_M1800_",
    "mfv_stopld_tau030000um_M2000_",
    "mfv_stopld_tau030000um_M2200_"
]

#### TM MC 1jet 1lep######### 

TM_MC_10mm_2018 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002202/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_0j_2018"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002235/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_1j_2018"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002309/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_2j_2018"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_003057/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_2018"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_003203/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_2018"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_003129/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_semilep_2018"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002341/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM10_2018"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002414/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM50_2018"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002447/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ww_2018"
    },
    "wz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002521/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wz_2018"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251002_002553/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "zz_2018"
    },
}

TM_MC_0p3mm_2018 = {

    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_030929/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "wjetstolnu_0j_2018"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031008/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "wjetstolnu_1j_2018"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031049/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "wjetstolnu_2j_2018"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_030221/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "ttbar_lep_2018"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_030339/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "ttbar_lep_2018"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_030301/0000/movedtree_{i}" for i in range(1, 200)],
        "type": "ttbar_semilep_2018"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031128/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "dyjetstollM10_2018"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031207/0000/movedtree_{i}" for i in range(1, 63)],
        "type": "dyjetstollM50_2018"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031245/0000/movedtree_{i}" for i in range(1, 65)],
        "type": "ww_2018"
    },
    "wz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031324/0000/movedtree_{i}" for i in range(1, 38)],
        "type": "wz_2018"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_031402/0000/movedtree_{i}" for i in range(1, 15)],
        "type": "zz_2018"
    },
}

TM_MC_10mm_2017 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021519/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_0j_2017"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021552/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_1j_2017"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021626/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_2j_2017"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251003_233716/0000/movedtree_{i}" for i in range(1, 60)], #warning : possible ranges are from (1-9, 10-22, 25-69, 71-78, 79-81)
        "type": "ttbar_lep_2017"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251003_233823/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_2017"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251003_233751/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_semilep_2017"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021659/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM10_2017"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM50_2017"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021806/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ww_2017"
    },
    "wz": {
        "files": [f"/store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021913/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wz_2017"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021840/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "zz_2017"
    },
}

TM_MC_0p3mm_2017 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024145/0000/movedtree_{i}" for i in range(1, 100)], #warning can only do : (1-11, 14-46, 47-84 ...)
        "type": "wjetstolnu_0j_2017"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024224/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "wjetstolnu_1j_2017"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024302/0000/movedtree_{i}" for i in range(1, 70)],
        "type": "wjetstolnu_2j_2017"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_022959/0000/movedtree_{i}" for i in range(1, 60)], #warning; can only do : (3-7, 8-11, 13-15, 18-21, 22-26, 27-25...?)
        "type": "ttbar_lep_2017"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023115/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "ttbar_lep_2017"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023037/0000/movedtree_{i}" for i in range(5, 105)], #warning : can only do (1-4, 5-181, ...)
        "type": "ttbar_semilep_2017"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024341/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "dyjetstollM10_2017"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024419/0000/movedtree_{i}" for i in range(1, 74)],
        "type": "dyjetstollM50_2017"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024458/0000/movedtree_{i}" for i in range(1, 68)],
        "type": "ww_2017"
    },
    "wz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024535/0000/movedtree_{i}" for i in range(1, 11)],
        "type": "wz_2017"
    },
    "zz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024614/0000/movedtree_{i}" for i in range(1, 37)],
        "type": "zz_2017"
    },
}


TM_MC_10mm_20161 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000009/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_0j_20161"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000039/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_1j_20161"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000110/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_2j_20161"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251226_235838/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_20161"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251226_235938/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_20161"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251226_235907/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_semilep_20161"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000140/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM10_20161"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000209/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM50_20161"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000238/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ww_20161"
    },
    "wz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000336/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wz_20161"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000308/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "zz_20161"
    },
}

TM_MC_0p3mm_20161 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234355/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "wjetstolnu_0j_20161"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234426/0000/movedtree_{i}" for i in range(1, 100)],
        "type": "wjetstolnu_1j_20161"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234457/0000/movedtree_{i}" for i in range(1, 59)],
        "type": "wjetstolnu_2j_20161"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234222/0000/movedtree_{i}" for i in range(1, 36)],
        "type": "ttbar_lep_20161"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234326/0000/movedtree_{i}" for i in range(1, 70)],
        "type": "ttbar_lep_20161"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234251/0000/movedtree_{i}" for i in range(11, 119)], #warning only for ranges (1-10, 11-1119)
        "type": "ttbar_semilep_20161"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234527/0000/movedtree_{i}" for i in range(1, 95)],
        "type": "dyjetstollM10_20161"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234555/0000/movedtree_{i}" for i in range(1, 58)],
        "type": "dyjetstollM50_20161"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234622/0000/movedtree_{i}" for i in range(1, 62)],
        "type": "ww_20161"
    },
    "wz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234753/0000/movedtree_{i}" for i in range(1, 12)],
        "type": "wz_20161"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20161/251226_234653/0000/movedtree_{i}" for i in range(1, 35)],
        "type": "zz_20161"
    },
}


TM_MC_10mm_20162 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213451/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_0j_20162"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213539/0000/movedtree_{i}" for i in range(1, 60)], #warning only for range (1-81, 82-115)
        "type": "wjetstolnu_1j_20162"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213628/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wjetstolnu_2j_20162"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213224/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_20162"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213403/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_lep_20162"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213313/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ttbar_semilep_20162"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213715/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM10_20162"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213804/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "dyjetstollM50_20162"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213850/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "ww_20162"
    },
    "wz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_214026/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "wz_20162"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_213939/0000/movedtree_{i}" for i in range(1, 60)],
        "type": "zz_20162"
    },
}


TM_MC_0p3mm_20162 = {
    "wjetstolnu_0j": {
        "files": [f"//store/user/awarden/WJetsToLNu_0J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215515/0000/movedtree_{i}" for i in range(1, 108)],
        "type": "wjetstolnu_0j_20162"
    },
    "wjetstolnu_1j": {
        "files": [f"//store/user/awarden/WJetsToLNu_1J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215554/0000/movedtree_{i}" for i in range(1, 114)],
        "type": "wjetstolnu_1j_20162"
    },
    "wjetstolnu_2j": {
        "files": [f"//store/user/awarden/WJetsToLNu_2J_TuneCP5_13TeV-amcatnloFXFX-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215633/0000/movedtree_{i}" for i in range(1, 64)],
        "type": "wjetstolnu_2j_20162"
    },
    "ttbar_lep": {
        "files": [f"//store/user/awarden/TTTo2L2Nu_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215309/0000/movedtree_{i}" for i in range(1, 66)],
        "type": "ttbar_lep_20162"
    },
    "ttbar_had": {
        "files": [f"//store/user/awarden/TTToHadronic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215434/0000/movedtree_{i}" for i in range(1, 107)],
        "type": "ttbar_lep_20162"
    },
    "ttbar_semilep": {
        "files": [f"//store/user/awarden/TTToSemiLeptonic_TuneCP5_13TeV-powheg-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215350/0000/movedtree_{i}" for i in range(1, 193)],
        "type": "ttbar_semilep_20162"
    },
    "dyjetstollM10": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-10to50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215717/0000/movedtree_{i}" for i in range(1, 74)],
        "type": "dyjetstollM10_20162"
    },
    "dyjetstollM50": {
        "files": [f"//store/user/awarden/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215802/0000/movedtree_{i}" for i in range(1, 55)],
        "type": "dyjetstollM50_20162"
    },
    "ww": {
        "files": [f"//store/user/awarden/WW_TuneCP5_13TeV-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215846/0000/movedtree_{i}" for i in range(1, 69)],
        "type": "ww_20162"
    },
    "wz": {
        "files": [f"//store/user/awarden/WZ_TuneCP5_13TeV-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_220003/0000/movedtree_{i}" for i in range(1, 12)],
        "type": "wz_20162"
    },
    "zz": {
        "files": [f"//store/user/awarden/ZZ_TuneCP5_13TeV-pythia8/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20162/251226_215924/0000/movedtree_{i}" for i in range(1, 36)],
        "type": "zz_20162"
    },
}

#### TM Data 1jet 1lep ######### 

TM_DATA_10mm_2018 = {
    "SingleMuon2018A" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_225822/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2018A"
    },
    "SingleMuon2018B" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_225856/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2018B"
    },
    "SingleMuon2018C" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_225929/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2018C"
    },
    "SingleMuon2018D" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_230003/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2018D"
    },
    "EGamma2018A" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_230036/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "EGamma2018A"
    },
    "EGamma2018B" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_230110/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "EGamma2018B"
    },
    "EGamma2018C" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_230146/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "EGamma2018C"
    },
    "EGamma2018D" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_2018/251003_230219/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "EGamma2018D"
    },
}

TM_DATA_0p3mm_2018 = {
    "SingleMuon2018A" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_041627/0000/movedtree_{i}" for i in range(1, 953)],
        "type": "SingleMuon2018A"
    },
    "SingleMuon2018B" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_041705/0000/movedtree_{i}" for i in range(1, 436)],
        "type": "SingleMuon2018B"
    },
    "SingleMuon2018C" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_041745/0000/movedtree_{i}" for i in range(1, 429)],
        "type": "SingleMuon2018C"
    },
    "SingleMuon2018D" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_041823/0000/movedtree_{i}" for i in range(294, 999)],
        "type": "SingleMuon2018D"
    },
    "EGamma2018A" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_041902/0000/movedtree_{i}" for i in range(1, 999)],
        "type": "EGamma2018A"
    },
    "EGamma2018B" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_041941/0000/movedtree_{i}" for i in range(1, 683)],
        "type": "EGamma2018B"
    },
    "EGamma2018C" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_042019/0000/movedtree_{i}" for i in range(292, 715)], #warning, only for (10-291, 292-715)
        "type": "EGamma2018C"
    },
    "EGamma2018D" : {
        "files" : [f"//store/user/awarden/EGamma/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2018/251106_042057/0000/movedtree_{i}" for i in range(1, 999)], #this one has files form 1-3000; would need to change 0000 -> 1000/2000/3000 accordingly
        "type": "EGamma2018D"
    },
}

TM_DATA_10mm_2017 = {
    "SingleMuon2017B" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_020701/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2017B"
    },
    "SingleMuon2017C" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_020734/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2017C"
    },
    "SingleMuon2017D" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_020807/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2017D"
    },
    "SingleMuon2017E" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_020841/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2017E"
    },
    "SingleMuon2017F" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_020914/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleMuon2017F"
    },

    "SingleElectron2017B" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_020947/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017B"
    },
    "SingleElectron2017C" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021020/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017C"
    },
    "SingleElectron2017D" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021054/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017D"
    },
    "SingleElectron2017E" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021126/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017E"
    },
    "SingleElectron2017F" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021200/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017F"
    },
    "SinglePhoton2017B" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021232/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017B"
    },
    "SinglePhoton2017C" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021306/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017C"
    },
    "SinglePhoton2017D" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021339/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017D"
    },
    "SinglePhoton2017E" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021413/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017E"
    },
    "SinglePhoton2017F" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_2017/251004_021445/0000/movedtree_{i}" for i in range(1, 400)],
        "type": "SingleELectron2017F"
    },
}

TM_DATA_0p3mm_2017 = {
    "SingleMuon2017B" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023154/0000/movedtree_{i}" for i in range(1, 390)],
        "type": "SingleMuon2017B"
    },
    "SingleMuon2017C" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023232/0000/movedtree_{i}" for i in range(1, 500)],
        "type": "SingleMuon2017C"
    },
    "SingleMuon2017D" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023312/0000/movedtree_{i}" for i in range(1, 216)],
        "type": "SingleMuon2017D"
    },
    "SingleMuon2017E" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023349/0000/movedtree_{i}" for i in range(1, 493)],
        "type": "SingleMuon2017E"
    },
    "SingleMuon2017F" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023429/0000/movedtree_{i}" for i in range(1, 798)],
        "type": "SingleMuon2017F"
    },

    "SingleElectron2017B" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023507/0000/movedtree_{i}" for i in range(1, 190)],
        "type": "SingleELectron2017B"
    },
    "SingleElectron2017C" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023545/0000/movedtree_{i}" for i in range(1, 436)],
        "type": "SingleELectron2017C"
    },
    "SingleElectron2017D" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023623/0000/movedtree_{i}" for i in range(1, 188)],
        "type": "SingleELectron2017D"
    },
    "SingleElectron2017E" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023704/0000/movedtree_{i}" for i in range(1, 397)],
        "type": "SingleELectron2017E"
    },
    "SingleElectron2017F" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023742/0000/movedtree_{i}" for i in range(1, 524)],
        "type": "SingleELectron2017F"
    },
    "SinglePhoton2017B" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023832/0000/movedtree_{i}" for i in range(1, 55)],
        "type": "SingleELectron2017B"
    },
    "SinglePhoton2017C" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023910/0000/movedtree_{i}" for i in range(1, 140)],
        "type": "SingleELectron2017C"
    },
    "SinglePhoton2017D" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_023951/0000/movedtree_{i}" for i in range(1, 35)],
        "type": "SingleELectron2017D"
    },
    "SinglePhoton2017E" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024028/0000/movedtree_{i}" for i in range(1, 87)],
        "type": "SingleELectron2017E"
    },
    "SinglePhoton2017F" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_2017/251106_024107/0000/movedtree_{i}" for i in range(1, 151)],
        "type": "SingleELectron2017F"
    },
}


TM_DATA_10mm_20161 = {
    "SingleMuon20161B" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000546/0000/movedtree_{i}" for i in range(1, 329)],
        "type": "SingleMuon20161B"
    },
    "SingleMuon20161C" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000614/0000/movedtree_{i}" for i in range(1, 149)],
        "type": "SingleMuon20161C"
    },
    "SingleMuon20161D" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000645/0000/movedtree_{i}" for i in range(1, 210)],
        "type": "SingleMuon20161D"
    },
    "SingleMuon20161E" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000724/0000/movedtree_{i}" for i in range(1, 212)],
        "type": "SingleMuon20161E"
    },
    "SingleMuon20161F" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_000815/0000/movedtree_{i}" for i in range(1, 145)],
        "type": "SingleMuon20161F"
    },

    "SingleElectron20161B2" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001417/0000/movedtree_{i}" for i in range(1, 634)],
        "type": "SingleELectron20161B2"
    },
    "SingleElectron20161C" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001446/0000/movedtree_{i}" for i in range(1, 272)],
        "type": "SingleELectron20161C"
    },
    "SingleElectron20161D" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001514/0000/movedtree_{i}" for i in range(1, 379)],
        "type": "SingleELectron20161D"
    },
    "SingleElectron20161E" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001545/0000/movedtree_{i}" for i in range(1, 335)],
        "type": "SingleELectron20161E"
    },
    "SingleElectron20161F" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001616/0000/movedtree_{i}" for i in range(1, 184)],
        "type": "SingleELectron20161F"
    },
    "SinglePhoton20161B" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001644/0000/movedtree_{i}" for i in range(1, 133)],
        "type": "SingleELectron20161B"
    },
    "SinglePhoton20161C" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001713/0000/movedtree_{i}" for i in range(1, 64)],
        "type": "SingleELectron20161C"
    },
    "SinglePhoton20161D" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001742/0000/movedtree_{i}" for i in range(1, 80)],
        "type": "SingleELectron20161D"
    },
    "SinglePhoton20161E" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001811/0000/movedtree_{i}" for i in range(1, 66)],
        "type": "SingleELectron20161E"
    },
    "SinglePhoton20161F" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_20161/251227_001921/0000/movedtree_{i}" for i in range(1, 47)],
        "type": "SingleELectron20161F"
    },
}

TM_DATA_0p3mm_20161 = {
    "SingleMuon20161B" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_233226/0000/movedtree_{i}" for i in range(1, 329)],
        "type": "SingleMuon20161B"
    },
    "SingleMuon20161C" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_233252/0000/movedtree_{i}" for i in range(1, 149)],
        "type": "SingleMuon20161C"
    },
    "SingleMuon20161D" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_233322/0000/movedtree_{i}" for i in range(1, 210)],
        "type": "SingleMuon20161D"
    },
    "SingleMuon20161E" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_233352/0000/movedtree_{i}" for i in range(1, 212)],
        "type": "SingleMuon20161E"
    },
    "SingleMuon20161F" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_233419/0000/movedtree_{i}" for i in range(1, 145)],
        "type": "SingleMuon20161F"
    },

    "SingleElectron20161B2" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232512/0000/movedtree_{i}" for i in range(1, 634)],
        "type": "SingleELectron20161B2"
    },
    "SingleElectron20161C" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232541/0000/movedtree_{i}" for i in range(1, 272)],
        "type": "SingleELectron20161C"
    },
    "SingleElectron20161D" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232609/0000/movedtree_{i}" for i in range(1, 379)],
        "type": "SingleELectron20161D"
    },
    "SingleElectron20161E" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232636/0000/movedtree_{i}" for i in range(1, 335)],
        "type": "SingleELectron20161E"
    },
    "SingleElectron20161F" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232703/0000/movedtree_{i}" for i in range(1, 184)],
        "type": "SingleELectron20161F"
    },
    "SinglePhoton20161B" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232733/0000/movedtree_{i}" for i in range(1, 133)],
        "type": "SingleELectron20161B"
    },
    "SinglePhoton20161C" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232800/0000/movedtree_{i}" for i in range(1, 64)],
        "type": "SingleELectron20161C"
    },
    "SinglePhoton20161D" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232830/0000/movedtree_{i}" for i in range(1, 80)],
        "type": "SingleELectron20161D"
    },
    "SinglePhoton20161E" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232900/0000/movedtree_{i}" for i in range(1, 66)],
        "type": "SingleELectron20161E"
    },
    "SinglePhoton20161F" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_0p3_20161/251226_232928/0000/movedtree_{i}" for i in range(1, 47)],
        "type": "SingleELectron20161F"
    },
}

TM_DATA_10mm_20162 = {
    "SingleMuon20162F" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211105/0000/movedtree_{i}" for i in range(1, 21)],
        "type": "SingleMuon20162F"
    },
    "SingleMuon20162G" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211153/0000/movedtree_{i}" for i in range(1, 363)],
        "type": "SingleMuon20162G"
    },
    "SingleMuon20162H" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211243/0000/movedtree_{i}" for i in range(1, 452)],
        "type": "SingleMuon20162H"
    },
    "SingleElectron20162F" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211412/0000/movedtree_{i}" for i in range(1, 31)],
        "type": "SingleELectron20162F"
    },
    "SingleElectron20162G" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211506/0000/movedtree_{i}" for i in range(1, 444)],
        "type": "SingleELectron20162G"
    },
    "SingleElectron20162H" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211555/0000/movedtree_{i}" for i in range(1, 392)],
        "type": "SingleELectron20162H"
    },
    "SinglePhoton20162F" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211642/0000/movedtree_{i}" for i in range(1, 8)],
        "type": "SingleELectron20162F"
    },
    "SinglePhoton20162G" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211744/0000/movedtree_{i}" for i in range(1, 108)],
        "type": "SingleELectron20162G"
    },
    "SinglePhoton20162H" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV15Lepm1jet1lep_promptlep_20162/251226_211836/0000/movedtree_{i}" for i in range(1, 114)],
        "type": "SingleELectron20162H"
    },

}

TM_DATA_0p3mm_20162 = {
    "SingleMuon20162F" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_231516/0000/movedtree_{i}" for i in range(1, 21)],
        "type": "SingleMuon20162F"
    },
    "SingleMuon20162G" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_231559/0000/movedtree_{i}" for i in range(1, 363)],
        "type": "SingleMuon20162G"
    },
    "SingleMuon20162H" : {
        "files" : [f"//store/user/awarden/SingleMuon/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_231643/0000/movedtree_{i}" for i in range(1, 452)],
        "type": "SingleMuon20162H"
    },

    "SingleElectron20162F" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_231810/0000/movedtree_{i}" for i in range(1, 31)],
        "type": "SingleELectron20162F"
    },
    "SingleElectron20162G" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_231852/0000/movedtree_{i}" for i in range(1, 444)],
        "type": "SingleELectron20162G"
    },
    "SingleElectron20162H" : {
        "files" : [f"//store/user/awarden/SingleElectron/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_231937/0000/movedtree_{i}" for i in range(1, 392)],
        "type": "SingleELectron20162H"
    },
    "SinglePhoton20162F" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_232017/0000/movedtree_{i}" for i in range(1, 8)],
        "type": "SingleELectron20162F"
    },
    "SinglePhoton20162G" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_232103/0000/movedtree_{i}" for i in range(1, 108)],
        "type": "SingleELectron20162G"
    },
    "SinglePhoton20162H" : {
        "files" : [f"//store/user/awarden/SinglePhoton/TrackMoverULV14Lepm1jet1lep_promptlep_0p3_20162/251226_232145/0000/movedtree_{i}" for i in range(1, 114)],
        "type": "SingleELectron20162H"
    },
}