import uproot
import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from parameterSet import *
import random 
from math import sqrt
from prettytable import PrettyTable 
## FROM ANG's ML FRAMEWORK ## 

#when want to debug column order/names
#pd.set_option("display.max_columns", None)


#units : pb ? 
fns_xsec_UL = {
    "qcdmupt15": 2.39e5, 
    "qcdempt015": 1.324e6, 
    "qcdempt020": 4.896e6, 
    "qcdempt030": 6.447e6, 
    "qcdempt050": 1.988e6, 
    "qcdempt080": 3.675e5, 
    "qcdempt120": 6.659e4, 
    "qcdempt170": 1.662e4, 
    "qcdempt300": 1104.0,
    "qcdbctoept015": 1.862e5, 
    "qcdbctoept020": 3.038e5, 
    "qcdbctoept030": 3.623e5, 
    "qcdbctoept080": 3.37e4, 
    "qcdbctoept170": 2.125e3, 
    "qcdbctoept250": 562.5, 
    "wjetstolnu_0j":52.780e3,
    "wjetstolnu_1j":8.832e3,
    "wjetstolnu_2j":3.276e3,
    "dyjetstollM10": 1.589e4, 
    "dyjetstollM50": 5.398e3, 
    "ttbar_lep":88.29,
    "ttbar_semilep":365.34,
    "ttbar_had":377.96,
    "ww": 7.587e1,
    "wz": 2.756e1,
    "zz": 1.214e1,
    # all at 1fb : (for plots after training) and for training
    "M0200": 10e-4,
    "M0300": 10e-4,
    "M0400": 10e-4,
    "M0600": 10e-4,
    "M0800": 10e-4,
    "M1000": 10e-4,
    "M1200": 10e-4,
    "M1400": 10e-4,
    "M1600": 10e-4,
    "M1800": 10e-4,
    "M2000": 10e-4,
    "M2200": 10e-4
}

#https://www.hepdata.net/record/114240
#units : pb
obs_xsec_sig = {
   "mfv_stoplb_tau000100um_M0200": 0.58729,
   "mfv_stoplb_tau000100um_M0300": 0.087417,
   "mfv_stoplb_tau000100um_M0400": 0.056512,
   "mfv_stoplb_tau000100um_M0600": 0.039454,
   "mfv_stoplb_tau000100um_M0800": 0.031898,
   "mfv_stoplb_tau000100um_M1000": 0.029943,
   "mfv_stoplb_tau000100um_M1200": 0.029061,
   "mfv_stoplb_tau000100um_M1400": 0.029113,
   "mfv_stoplb_tau000100um_M1600": 0.032944,
   "mfv_stoplb_tau000100um_M1800": 0.031086,
   "mfv_stoplb_tau000300um_M0200": 0.056088,
   "mfv_stoplb_tau000300um_M0300": 0.011271,
   "mfv_stoplb_tau000300um_M0400": 0.0083956,
   "mfv_stoplb_tau000300um_M0600": 0.0055199,
   "mfv_stoplb_tau000300um_M0800": 0.0048278,
   "mfv_stoplb_tau000300um_M1000": 0.0041945,
   "mfv_stoplb_tau000300um_M1200": 0.0041796,
   "mfv_stoplb_tau000300um_M1400": 0.0040633,
   "mfv_stoplb_tau000300um_M1600": 0.0037834,
   "mfv_stoplb_tau000300um_M1800": 0.0039159,
   "mfv_stoplb_tau001000um_M0200": 0.0099544,
   "mfv_stoplb_tau001000um_M0300": 0.0023589,
   "mfv_stoplb_tau001000um_M0400": 0.0018708,
   "mfv_stoplb_tau001000um_M0600": 0.0015617,
   "mfv_stoplb_tau001000um_M0800": 0.0013421,
   "mfv_stoplb_tau001000um_M1000": 0.0012481,
   "mfv_stoplb_tau001000um_M1200": 0.0011913,
   "mfv_stoplb_tau001000um_M1400": 0.0011646,
   "mfv_stoplb_tau001000um_M1600": 0.0011704,
   "mfv_stoplb_tau001000um_M1800": 0.0011092,
   "mfv_stoplb_tau010000um_M0200": 0.0020732,
   "mfv_stoplb_tau010000um_M0300": 0.00047991,
   "mfv_stoplb_tau010000um_M0400": 0.00039428,
   "mfv_stoplb_tau010000um_M0600": 0.00033675,
   "mfv_stoplb_tau010000um_M0800": 0.00030003,
   "mfv_stoplb_tau010000um_M1000": 0.00027265,
   "mfv_stoplb_tau010000um_M1200": 0.00028544,
   "mfv_stoplb_tau010000um_M1400": 0.00027938,
   "mfv_stoplb_tau010000um_M1600": 0.00027559,
   "mfv_stoplb_tau010000um_M1800": 0.00027162,
   "mfv_stoplb_tau030000um_M0200": 0.0021528,
   "mfv_stoplb_tau030000um_M0300": 0.0005184,
   "mfv_stoplb_tau030000um_M0400": 0.00043829,
   "mfv_stoplb_tau030000um_M0600": 0.00033538,
   "mfv_stoplb_tau030000um_M0800": 0.00031735,
   "mfv_stoplb_tau030000um_M1000": 0.00029557,
   "mfv_stoplb_tau030000um_M1200": 0.00027376,
   "mfv_stoplb_tau030000um_M1400": 0.00028559,
   "mfv_stoplb_tau030000um_M1600": 0.00027097,
   "mfv_stoplb_tau030000um_M1800": 0.00025244,

   "mfv_stopld_tau000100um_M0200": 0.20249,
   "mfv_stopld_tau000100um_M0300": 0.08676,
   "mfv_stopld_tau000100um_M0400": 0.059495,
   "mfv_stopld_tau000100um_M0600": 0.039177,
   "mfv_stopld_tau000100um_M0800": 0.032749,
   "mfv_stopld_tau000100um_M1000": 0.029008,
   "mfv_stopld_tau000100um_M1200": 0.031233,
   "mfv_stopld_tau000100um_M1400": 0.028189,
   "mfv_stopld_tau000100um_M1600": 0.035094,
   "mfv_stopld_tau000100um_M1800": 0.031625,
   "mfv_stopld_tau000300um_M0200": 0.019307,
   "mfv_stopld_tau000300um_M0300": 0.011338,
   "mfv_stopld_tau000300um_M0400": 0.0077609,
   "mfv_stopld_tau000300um_M0600": 0.0058873,
   "mfv_stopld_tau000300um_M0800": 0.0052771,
   "mfv_stopld_tau000300um_M1000": 0.0042533,
   "mfv_stopld_tau000300um_M1200": 0.0041326,
   "mfv_stopld_tau000300um_M1400": 0.003963,
   "mfv_stopld_tau000300um_M1600": 0.004096,
   "mfv_stopld_tau000300um_M1800": 0.0041176,
   "mfv_stopld_tau001000um_M0200": 0.0032895,
   "mfv_stopld_tau001000um_M0300": 0.0024203,
   "mfv_stopld_tau001000um_M0400": 0.0020203,
   "mfv_stopld_tau001000um_M0600": 0.0015625,
   "mfv_stopld_tau001000um_M0800": 0.001381,
   "mfv_stopld_tau001000um_M1000": 0.0012544,
   "mfv_stopld_tau001000um_M1200": 0.0011988,
   "mfv_stopld_tau001000um_M1400": 0.0011887,
   "mfv_stopld_tau001000um_M1600": 0.0011265,
   "mfv_stopld_tau001000um_M1800": 0.0012407,
   "mfv_stopld_tau010000um_M0200": 0.00055159,
   "mfv_stopld_tau010000um_M0300": 0.00047238,
   "mfv_stopld_tau010000um_M0400": 0.0004197,
   "mfv_stopld_tau010000um_M0600": 0.00034128,
   "mfv_stopld_tau010000um_M0800": 0.00029741,
   "mfv_stopld_tau010000um_M1000": 0.00029582,
   "mfv_stopld_tau010000um_M1200": 0.00029454,
   "mfv_stopld_tau010000um_M1400": 0.00027886,
   "mfv_stopld_tau010000um_M1600": 0.00026907,
   "mfv_stopld_tau010000um_M1800": 0.00027097,
   "mfv_stopld_tau030000um_M0200": 0.00067462,
   "mfv_stopld_tau030000um_M0300": 0.00048497,
   "mfv_stopld_tau030000um_M0400": 0.00040738,
   "mfv_stopld_tau030000um_M0600": 0.00034932,
   "mfv_stopld_tau030000um_M0800": 0.0003171,
   "mfv_stopld_tau030000um_M1000": 0.0002924,
   "mfv_stopld_tau030000um_M1200": 0.00028431,
   "mfv_stopld_tau030000um_M1400": 0.00029887,
   "mfv_stopld_tau030000um_M1600": 0.00028348,
   "mfv_stopld_tau030000um_M1800": 0.0002563,
}


bkgfns_xsec_UL = {
    "wjetstolnu_0j":52.780e3,
    "wjetstolnu_1j":8.832e3,
    "wjetstolnu_2j":3.276e3,
    "dyjetstollM10": 1.589e4, 
    "dyjetstollM50": 5.398e3, 
    "ttbar_lep":88.29,
    "ttbar_semilep":365.34,
    "ttbar_had":377.96,
    "ww": 7.587e1,
    "wz": 2.756e1,
    "zz": 1.214e1, 
    
    "qcdmupt15": 2.39e5, 
    "qcdempt015": 1.324e6, 
    "qcdempt020": 4.896e6, 
    "qcdempt030": 6.447e6, 
    "qcdempt050": 1.988e6, 
    "qcdempt080": 3.675e5, 
    "qcdempt120": 6.659e4, 
    "qcdempt170": 1.662e4, 
    "qcdempt300": 1104.0,
    "qcdbctoept015": 1.862e5, 
    "qcdbctoept020": 3.038e5, 
    "qcdbctoept030": 3.623e5, 
    "qcdbctoept080": 3.37e4, 
    "qcdbctoept170": 2.125e3, 
    "qcdbctoept250": 562.5, 
}

qcd_xsec_UL = {
    "qcdmupt15": 2.39e5, 
    "qcdempt015": 1.324e6, 
    "qcdempt020": 4.896e6, 
    "qcdempt030": 6.447e6, 
    "qcdempt050": 1.988e6, 
    "qcdempt080": 3.675e5, 
    "qcdempt120": 6.659e4, 
    "qcdempt170": 1.662e4, 
    "qcdempt300": 1104.0,
    "qcdbctoept015": 1.862e5, 
    "qcdbctoept020": 3.038e5, 
    "qcdbctoept030": 3.623e5, 
    "qcdbctoept080": 3.37e4, 
    "qcdbctoept170": 2.125e3, 
    "qcdbctoept250": 562.5, 
}

#[20161, 20162, 2017, 2018]
#they are now updated to be sumw (not nevents) #updated for V15
bkgfns_nevents_UL = {
    'ww'            : [15859130.78314209, 15821137.255004883, 15634116.19909668, 15679122.714294434],
    'wz'            : [1282000.0, 1151000.0, 2706000, 7940000.0],
    'zz'            : [7934000.0, 7584000.0, 7889000, 3526000.0],
    'wjetstolnu_0j' : [9088373077968.0, 9537522521680.0, 10105740204784.0, 10267506479408.0],
    'wjetstolnu_1j' : [7679103342820.0, 7638712635586.0, 8197362133364.0, 8404216691936.0],
    'wjetstolnu_2j' : [2153061825654.375, 1998516621183.0, 2350904521283.0, 2323042814207.0],
    'dyjetstollM10' : [25799525.0, 23706672.0, 68480179.0, 99288125.0], 
    'dyjetstollM50' : [95170542.0, 75037429.0, 103344974.0, 87076693.0],
    "ttbar_lep"     : [2599997650.7421875, 2983374097.625, 6260692809.65625, 10529017903.671875],
    "ttbar_semilep" : [39772201213.0, 42924302725.46875, 106922077987.125, 141643480057.8125],
    "ttbar_had"     : [30637863003.5, 34335136260.4375, 70705708871.75, 107749448981.0625],
    'qcdmupt15'     : [8685279.0, 8884250.0, 17716270.0, 17392472.0],
    'qcdempt015'    : [4063282.721008301, 4026788.1857910156, 7967858.632537842, 7084753.368560791],
    'qcdempt020'    : [7156445.364501953, 7134791.354766846, 14166154.329162598, 14328852.52368164],
    'qcdempt030'    : [4361931.0, 4351014.0, 8784542.0, 8574589.0], 
    'qcdempt050'    : [5440758.0, 5443934.0, 10210400.0, 10524400.0],
    'qcdempt080'    : [4848176.895812988, 4805600.834838867, 9617412.944702148, 9469962.101928711], 
    'qcdempt120'    : [4852628.3474731445, 5007404.357116699, 9904361.637878418, 9678015.188659668], 
    'qcdempt170'    : [1855461.0, 1861129.0, 3355294.0, 3714642.0], 
    'qcdempt300'    : [1142775.0, 1138742.0, 2214934.0, 2215994.0],
    'qcdbctoept015' : [9382689.644515991, 8337713.158611298, 18673107.791007996, 16551388.134628296],
    'qcdbctoept020' : [7913585.841163635, 7308537.329460144, 14171713.72380066, 14061668.048225403],
    'qcdbctoept030' : [7971435.430114746, 7718567.600219727, 15246295.051391602, 15366710.006835938],
    'qcdbctoept080' : [7690702.0, 7882938.0, 15571255.0, 15186397.0],
    'qcdbctoept170' : [7343309.676696777, 7864034.402832031, 15503825.88305664, 15736781.206726074],
    'qcdbctoept250' : [6856820.0, 8152626.0, 15557421.0, 15767690.0],
}

#new v15; used for training
ctau1_nevents_UL = {
    'mfv_stoplb_tau001000um_M0600' : [101849,   99575, 195368, 196032],
    'mfv_stoplb_tau001000um_M0800' : [100377,   99440, 197479, 202348],
    'mfv_stoplb_tau001000um_M2000' : [ 49731,   49333,  96450, 101090],
    'mfv_stoplb_tau001000um_M1200' : [ 97995,   98582, 197902, 199473],
    'mfv_stoplb_tau001000um_M1600' : [ 49741,   50163,  98921,  99806],
    'mfv_stoplb_tau001000um_M0400' : [ 99760,   99255, 197003, 199860],
    'mfv_stoplb_tau001000um_M0300' : [100049,   99219, 200296, 197602],
    'mfv_stoplb_tau001000um_M2200' : [ 49347,   49229,  95937,  97016],
    'mfv_stoplb_tau001000um_M1000' : [ 99632,   98557, 197193, 196748],
    'mfv_stoplb_tau001000um_M1800' : [ 49049,   49712,  98858, 100171],
    'mfv_stoplb_tau001000um_M1400' : [ 99778,   99508, 196297, 200807],
    'mfv_stoplb_tau001000um_M0200' : [ 99012,   97820, 196687, 198269],
    'mfv_stopld_tau001000um_M0200' : [ 99943,   97872, 198275, 200411],
    'mfv_stopld_tau001000um_M1600' : [ 50121,   50045,  99126, 100838],
    'mfv_stopld_tau001000um_M2200' : [ 50850,   48825,  98458,  98583],
    'mfv_stopld_tau001000um_M1200' : [100012,   99291, 201191, 200103],
    'mfv_stopld_tau001000um_M0800' : [ 98387,  100038, 200829, 199217],
    'mfv_stopld_tau001000um_M0400' : [ 99890,  100447, 197130, 200098],
    'mfv_stopld_tau001000um_M2000' : [ 49480,   47692,  98029,  95917],
    'mfv_stopld_tau001000um_M1400' : [ 99221,   98682, 198538, 196708],
    'mfv_stopld_tau001000um_M1800' : [ 49871,   49813, 101005,  99515],
    'mfv_stopld_tau001000um_M0300' : [ 99556,   99504, 199705, 200543],
    'mfv_stopld_tau001000um_M1000' : [ 98183,  100845, 198608, 196285],
    'mfv_stopld_tau001000um_M0600' : [ 98950,   99859, 203302, 199759],
}

#old v14 -> is this being used?? 
M200_nevents_UL = {
    'mfv_stoplb_tau001000um_M0200' : [99023,   99401, 196687, 198269],
    'mfv_stopld_tau001000um_M0200' : [99845,   99542, 198275, 200411],
    
    'mfv_stoplb_tau000100um_M0200' : [99188,   99793, 198760, 198986],
    'mfv_stopld_tau000100um_M0200' : [101080, 100260, 201843, 197970],
    
    'mfv_stoplb_tau000300um_M0200' : [100726,  99406, 198899, 199542],
    'mfv_stopld_tau000300um_M0200' : [98938,   99340, 199789, 198800],
    
    'mfv_stoplb_tau010000um_M0200' : [99012,   97820, 199948, 198147],
    'mfv_stopld_tau010000um_M0200' : [99943,   97872, 197403, 199856],
    
    'mfv_stoplb_tau030000um_M0200' : [99812,  101202, 199267, 197780],
    'mfv_stopld_tau030000um_M0200' : [99418,  100076, 198511, 202558], 
}
 

#V15 (No Genmatching) 
signal_nevents_UL = {
    'mfv_stoplb_tau000100um_M0200' : [ 99188,  99793, 198760, 198986],
    'mfv_stoplb_tau000100um_M0300' : [100222,  99857, 198231, 198372],
    'mfv_stoplb_tau000100um_M0400' : [100672,  98268, 197597, 200505],
    'mfv_stoplb_tau000100um_M0600' : [100158,  88960, 201812, 198211],
    'mfv_stoplb_tau000100um_M0800' : [ 98204, 100987, 198566, 202319],
    'mfv_stoplb_tau000100um_M1000' : [ 98890,  99539, 194928, 202114],
    'mfv_stoplb_tau000100um_M1200' : [ 99340, 100330, 199921, 197949],
    'mfv_stoplb_tau000100um_M1400' : [100444, 100112, 199322, 199272],
    'mfv_stoplb_tau000100um_M1600' : [ 99251,  99744, 202021, 199366],
    'mfv_stoplb_tau000100um_M1800' : [100766,  98144, 199639, 200523],
    'mfv_stoplb_tau000100um_M2000' : [ 97966,  99475, 194100, 193738],
    'mfv_stoplb_tau000100um_M2200' : [101761,  97679, 194048, 194557],
    
    'mfv_stopld_tau000100um_M0200' : [101080, 100260, 201843, 197970],
    'mfv_stopld_tau000100um_M0300' : [101171, 100170, 197379, 196635],
    'mfv_stopld_tau000100um_M0400' : [100509, 100052, 202735, 201643],
    'mfv_stopld_tau000100um_M0600' : [100034, 100954, 203406, 198964],
    'mfv_stopld_tau000100um_M0800' : [100466,  99282, 200077, 197872],
    'mfv_stopld_tau000100um_M1000' : [ 99017,  99376, 199076, 198858],
    'mfv_stopld_tau000100um_M1200' : [ 99830,  99574, 198263, 195354],
    'mfv_stopld_tau000100um_M1400' : [100303,  99545, 198812, 200045],
    'mfv_stopld_tau000100um_M1600' : [ 98875, 100675, 201051, 201300],
    'mfv_stopld_tau000100um_M1800' : [ 99761,  99094, 200828, 202746],
    'mfv_stopld_tau000100um_M2000' : [ 96514,  98918, 193665, 195414],
    'mfv_stopld_tau000100um_M2200' : [ 99328, 101320, 196226, 201142],
   
    'mfv_stoplb_tau000300um_M0200' : [100726,  99406, 198899, 199542],
    'mfv_stoplb_tau000300um_M0300' : [100150,  99010, 198170, 203023],
    'mfv_stoplb_tau000300um_M0400' : [ 98457, 100008, 200230, 200842],
    'mfv_stoplb_tau000300um_M0600' : [ 98762, 86231, 201839, 199368],
    'mfv_stoplb_tau000300um_M0800' : [100784, 100012, 197615, 200738],
    'mfv_stoplb_tau000300um_M1000' : [ 99090,  99257, 200301, 196665],
    'mfv_stoplb_tau000300um_M1200' : [ 99010,  98676, 195189, 198241], 
    'mfv_stoplb_tau000300um_M1400' : [ 32507,  99840, 200304, 200098],
    'mfv_stoplb_tau000300um_M1600' : [ 99184,  99902, 199079, 202756],
    'mfv_stoplb_tau000300um_M1800' : [ 81729, 101235, 200792, 199868],
    'mfv_stoplb_tau000300um_M2000' : [ 92116,  96391, 179133, 198446],
    'mfv_stoplb_tau000300um_M2200' : [ 95835,  99019, 196523, 191071],

    'mfv_stopld_tau000300um_M0200' : [ 98938,  99340, 199789, 198800],
    'mfv_stopld_tau000300um_M0300' : [100455, 100594, 197934, 198796],
    'mfv_stopld_tau000300um_M0400' : [ 99765,  99431, 199890, 197079],
    'mfv_stopld_tau000300um_M0600' : [ 99611,  99589, 199321, 198408],  
    'mfv_stopld_tau000300um_M0800' : [ 98676,  99263, 200814, 202036],
    'mfv_stopld_tau000300um_M1000' : [ 99362, 100018, 198992, 199006],
    'mfv_stopld_tau000300um_M1200' : [ 99813,  99868, 195508, 199435],
    'mfv_stopld_tau000300um_M1400' : [ 98700,  99932, 194591, 202529],
    'mfv_stopld_tau000300um_M1600' : [ 98632, 100486, 196540, 197421],
    'mfv_stopld_tau000300um_M1800' : [100032,  99749, 198147, 199924],
    'mfv_stopld_tau000300um_M2000' : [ 97435,  98428, 198352, 197945],
    'mfv_stopld_tau000300um_M2200' : [100742,  98450, 191731, 191801],

    'mfv_stoplb_tau001000um_M0200' : [ 99012,  97820, 196687, 198269],
    'mfv_stoplb_tau001000um_M0300' : [100049,  99219, 200296, 197602],
    'mfv_stoplb_tau001000um_M0400' : [ 99760,  99255, 197003, 199860],
    'mfv_stoplb_tau001000um_M0600' : [101849,  99575, 195368, 196032],
    'mfv_stoplb_tau001000um_M0800' : [100377,  99440, 197479, 202348],
    'mfv_stoplb_tau001000um_M1000' : [ 99632,  98557, 197193, 196748],
    'mfv_stoplb_tau001000um_M1200' : [ 97995,  98582, 197902, 199473],
    'mfv_stoplb_tau001000um_M1400' : [ 99778,  99508, 196297, 200807],
    'mfv_stoplb_tau001000um_M1600' : [ 49741,  50163,  98921,  99806],
    'mfv_stoplb_tau001000um_M1800' : [ 49049,  49712,  98858, 100171],
    'mfv_stoplb_tau001000um_M2000' : [ 49731,  49333,  96450, 101090],
    'mfv_stoplb_tau001000um_M2200' : [ 49347,  49229,  95937,  97016],

    'mfv_stopld_tau001000um_M0200' : [ 99943,  97872, 198275, 200411],
    'mfv_stopld_tau001000um_M0300' : [ 99556,  99504, 199705, 200543],
    'mfv_stopld_tau001000um_M0400' : [ 99890, 100447, 197130, 200098],
    'mfv_stopld_tau001000um_M0600' : [ 98950,  99859, 203302, 199759],
    'mfv_stopld_tau001000um_M0800' : [ 98387, 100038, 200829, 199217],
    'mfv_stopld_tau001000um_M1000' : [ 98183, 100845, 198608, 196285],
    'mfv_stopld_tau001000um_M1200' : [100012,  99291, 201191, 200103],
    'mfv_stopld_tau001000um_M1400' : [ 99221,  98682, 198538, 196708],
    'mfv_stopld_tau001000um_M1600' : [ 50121,  50045,  99126, 100838],
    'mfv_stopld_tau001000um_M1800' : [ 49871,  49813, 101005,  99515],
    'mfv_stopld_tau001000um_M2000' : [ 49480,  47692,  98029,  95917],
    'mfv_stopld_tau001000um_M2200' : [ 50850,  48825,  98458,  98583],

    'mfv_stoplb_tau010000um_M0200' : [ 99023,  99401, 199948, 198147],
    'mfv_stoplb_tau010000um_M0300' : [ 98854, 101044, 199832, 196154],
    'mfv_stoplb_tau010000um_M0400' : [ 99343, 101168, 198737, 198963],
    'mfv_stoplb_tau010000um_M0600' : [ 99264, 100170, 197409, 197845],
    'mfv_stoplb_tau010000um_M0800' : [ 48963,  50027,  98799,  99747],
    'mfv_stoplb_tau010000um_M1000' : [ 49863,  47714,  98261,  99062],
    'mfv_stoplb_tau010000um_M1200' : [ 49944,  49832, 100156,  98201],
    'mfv_stoplb_tau010000um_M1400' : [ 49531,  49856,  98900,  99970],
    'mfv_stoplb_tau010000um_M1600' : [ 50317,  49227,  98745, 101586],
    'mfv_stoplb_tau010000um_M1800' : [ 49090,  50608, 101386, 101211],
    'mfv_stoplb_tau010000um_M2000' : [ 50696,  49264,  96567,  98274],
    'mfv_stoplb_tau010000um_M2200' : [ 48199,  50585,  98402, 101034],

    'mfv_stopld_tau010000um_M0200' : [ 99845,  99542, 197403, 199856],
    'mfv_stopld_tau010000um_M0300' : [100892,  99759, 197990, 197769],
    'mfv_stopld_tau010000um_M0400' : [ 99682,  99314, 201845, 198270],
    'mfv_stopld_tau010000um_M0600' : [ 99643, 100599, 194815, 200404],
    'mfv_stopld_tau010000um_M0800' : [ 50147,  49387,  99313, 100507],
    'mfv_stopld_tau010000um_M1000' : [ 49856,  49142,  98679,  98581],
    'mfv_stopld_tau010000um_M1200' : [ 49767,  49886, 100349,  98617],
    'mfv_stopld_tau010000um_M1400' : [ 49501,  49788,  98583, 100228],
    'mfv_stopld_tau010000um_M1600' : [ 49359,  49732, 100274,  99387],
    'mfv_stopld_tau010000um_M1800' : [ 49884,  49663,  99667,  99400],
    'mfv_stopld_tau010000um_M2000' : [ 47886,  48225,  97545,  96595],
    'mfv_stopld_tau010000um_M2200' : [ 49521,  50663,  96642,  99541],

    'mfv_stoplb_tau030000um_M0200' : [ 99812, 101202, 199267, 197780],
    'mfv_stoplb_tau030000um_M0300' : [ 99401,  99207, 200170, 196763],
    'mfv_stoplb_tau030000um_M0400' : [ 98676,  99198, 198930, 198368],
    'mfv_stoplb_tau030000um_M0600' : [100390, 100308, 200005, 201533],
    'mfv_stoplb_tau030000um_M0800' : [ 99164,  98586, 201690, 199087],
    'mfv_stoplb_tau030000um_M1000' : [ 99612,  99898, 200668, 199216],
    'mfv_stoplb_tau030000um_M1200' : [101825, 100391, 200464, 199458],
    'mfv_stoplb_tau030000um_M1400' : [ 99896,  99537, 198644, 200816],
    'mfv_stoplb_tau030000um_M1600' : [ 48712,  50181, 100284, 100560],
    'mfv_stoplb_tau030000um_M1800' : [ 49438,  49799, 100172, 100346],
    'mfv_stoplb_tau030000um_M2000' : [ 51447,  48853,  97266,  98953],
    'mfv_stoplb_tau030000um_M2200' : [ 48936,  49083, 100126,  96590],

    'mfv_stopld_tau030000um_M0200' : [ 99418, 100076, 198511, 202558],
    'mfv_stopld_tau030000um_M0300' : [ 99447,  99243, 199931, 198495],
    'mfv_stopld_tau030000um_M0400' : [ 99531,  99547, 198731, 203160],
    'mfv_stopld_tau030000um_M0600' : [101612, 100128, 199944, 200030],
    'mfv_stopld_tau030000um_M0800' : [ 99914, 100282, 200140, 197136],
    'mfv_stopld_tau030000um_M1000' : [100852,  51764, 199499, 197592],
    'mfv_stopld_tau030000um_M1200' : [ 99996,  99929, 200851, 200964],
    'mfv_stopld_tau030000um_M1400' : [ 99706, 101616, 200714, 201992],
    'mfv_stopld_tau030000um_M1600' : [ 50681,  49682, 100345,  97752],
    'mfv_stopld_tau030000um_M1800' : [ 49634,  50468,  99787,  98449],
    'mfv_stopld_tau030000um_M2000' : [ 49250,  49110, 103630,  95917],
    'mfv_stopld_tau030000um_M2200' : [ 46843,  49028,  98373,  97817],

}

################################################################################################
# A balanced picker for small datasets
def get_balanced_choices(data_list, k):
    """
    Returns a list of k elements from data_list with the most balanced 
    distribution possible using shuffling.
    """
    # Duplicate the list enough times to meet or exceed the required 'k'
    repeats = (k // len(data_list)) + 1
    extended_list = data_list * repeats
    
    # Shuffle the extended list
    random.shuffle(extended_list)
    
    # Return the first k elements
    return extended_list[:k]


def GetXsec(sample, year):
    nsample = sample[:sample.find('_',-7,-1)]
    #for signal, just get the mass to determine xsec (theory)
    if nsample.startswith("mfv_stop"):
        if (year == "20161" or year == "20162") :
            nsample = sample[-11:-6]
        else :
            nsample = sample[-10:-5]
    xsecs = fns_xsec_UL 
    if nsample not in xsecs:
        raise ValueError("Sample {} not available!!!".format(nsample))
    return xsecs[nsample]

#these are the experimental xsec 
def GetSigXsec(sample):
    nsample = sample[:sample.find('_',-7,-1)]
    xsecs = obs_xsec_sig
    if nsample not in xsecs:
        raise ValueError("Sample {} not available!!!".format(nsample))
    return xsecs[nsample]

def GetNevts_Pass(f):
    f = f["mfvMiniTree_Standard/t"]
    nevt = len(f['event'].array())
    return nevt

def GetNevts_Orig(sample, fileset, year):
    nsample = sample[:sample.find('_',-7,-1)] 
    if nsample not in fileset:
        raise ValueError("Sample {} not available!!!".format(nsample))
    if year == "20161" :
        nevents = fileset[nsample][0]
    elif year == "20162" : 
        nevents = fileset[nsample][1]
    elif year == "2017" :
        nevents = fileset[nsample][2] 
    elif year == "2018" :
        nevents = fileset[nsample][3]
    return nevents 

def merge_two_dicts(x, y):
    z = x.copy()   # start with keys and values of x
    z.update(y)    # modifies z with keys and values of y
    return z

# def merge_n_dicts(dicts):
#     super_dict = {}
#     for k in set(k for d in dicts for k in d):
#         super_dict[k] = [d[k] for d in dicts if k in d]
#     return super_dict
        
#this is for training/testing with background + 1mm signal 
def GetLoadFactor(fn,lumi, year):
    '''
    To make the fraction of background similar actual case (xsec normalization), 
    calculate the factor so that (Number_selected_events)*LoadFactor 
    represent the number of selected events from given sample at given luminosity
    '''
    #fileset = merge_two_dicts(bkgfns_nevents_UL, signal_nevents_UL)
    fileset = merge_two_dicts(bkgfns_nevents_UL, ctau1_nevents_UL) #for the training 
    #fileset = merge_two_dicts(bkgfns_nevents_UL, M200_nevents_UL)
    nevt_orig = GetNevts_Orig(fn, fileset=fileset, year=year) # total number of events before selection
    xsec = GetXsec(fn, year)
    print(xsec, lumi, nevt_orig)
    return xsec*lumi/nevt_orig #* (10**-6) ## CONVERTING FROM PB -> FB 

#used for qcd
def GetBkgLoadFactor(fn,lumi, year):
    nevt_orig = GetNevts_Orig(fn, fileset=bkgfns_nevents_UL, year=year)
    xsec = GetXsec(fn, year)
    return xsec*lumi/nevt_orig

def GetSigLoadFactor(fn,f,lumi, year):
    '''
    To make the fraction of background similar actual case (xsec normalization), 
    calculate the factor so that (Number_selected_events)*LoadFactor 
    represent the number of selected events from given sample at given luminosity
    '''
    nevt_orig = GetNevts_Orig(fn, fileset=signal_nevents_UL, year=year) # total number of events before selection
    xsec = GetXsec(fn, year)  #this is theoretical limits
    #xsec = GetSigXsec(fn) #this is most recent experimental limits 
    return xsec*lumi/nevt_orig #* (10**-6) ## CONVERTING FROM PB -> FB 


def _conditions(row):
    # #electron isolation
    if row["leading_leptype_inSV"] == 1 :
        if abs(row["leading_lepeta_inSV"]) <= 1.479 :
            if row["leading_lepiso_inSV"] < (0.0287 + 0.506/row["leading_leppt_inSV"]) :
                result = True
            else : result = False 
        else :
            if row["leading_lepiso_inSV"] < (0.0445 + 0.963/row["leading_leppt_inSV"]) :
                result = True
            else : result = False
    #muon isolation
    else :
        if row["leading_lepiso_inSV"] < 0.10:
            result = True
        else : result = False
    return result 


def GetData(fns, isSignal, lumi=59823, maxsigevt=1000, isTrainData=False, year="2018"):
    assert(not (isSignal and isTrainData))
    weights = PrettyTable(["sample", "loadfactor", "npass", "nyield"])

    #to be used in calculation of BDT test weights 
    n_yield = []
    n_pass = []
    
    #to equalize nsig events 
    maxsig_evt = 200000
    sig_evts = []
    
    #vars from tree + mass
    vtx_np = np.array([]).reshape(0,24)
    
    for fn in fns:
        print("Loading sample {}...".format(fn))
        #to be fixed ... better?
        if isSignal :
            f = uproot.open(fndirsig_remote+fn+'.root')

        else :
            #f = uproot.open(fndir+fn+'.root')
            f = uproot.open(fndir_remote+fn+'.root')

        f = f["mfvMiniTree_Standard/t"]
        if len(f['event'].array())==0:
          print( "no events!!!")
          continue
          
        vars_df = ak.to_dataframe(f.arrays(filter_name=var_from_tree, library="ak"))
        
        #select only events with a positive weight 
        pos_vars_df = vars_df[vars_df["weight"] > 0] #ttbar is the only one that needs removal of neg weights
        
        #select only vertices with a lepton 
        sel_vars_df = pos_vars_df[ (pos_vars_df["leading_leppasstrigpt_inSV"] == 1) & (pos_vars_df["leading_lephltmatched_inSV"] == 1)]
        sel_vars_df = sel_vars_df[ (sel_vars_df["leading_lepeta_inSV"].abs() < 2.4) ]
        sel_vars_df = sel_vars_df[ (sel_vars_df["leading_lepjet_pairdr"]) > 0.4 ]

        sel_vars_df = sel_vars_df.query( " (leading_leptype_inSV == 0 & leading_lepID_inSV > 1) or (leading_leptype_inSV == 1 & leading_lepID_inSV > 3)" )

        #print("vertices with a lepton : " , pos_vars_df[ (pos_vars_df["leading_leppt_inSV"] > 0)].shape[0])
        
        sel_vars_df["pass_reliso"] = sel_vars_df.apply(_conditions, axis=1)
        sel_vars_df = sel_vars_df.query("pass_reliso == True")

        #nevents that have passed and are going into the BDT 
        npass = sel_vars_df.index.get_level_values(0).nunique()
        
        #getting npass, nyield and printing the values per sample 
        n_pass.append(npass)

        #get mass for signal; for bkg -- assign random mass per event
        if isSignal :
            if (year == "20161" or year == "20162"):
                mass = fn[-10:-6]
            else :
                mass = fn[-9:-5]
                
            sel_vars_df["mass"] = mass
            sel_vars_df["type"] = "signal" #training only on 1mm lifetimes 

        else :
            mass_label = ["0200", "0300", "0400", "0600", "0800", "1000", "1200", "1400", "1600", "1800"]
            
            #test more even way to create ranom array using above mass choices: 
            mass = get_balanced_choices(mass_label, sel_vars_df.shape[0])
    
            sel_vars_df.loc[:, "mass"] = mass
            if (year == "20161" or year == "20162") :
                sel_vars_df["type"] = fn[:-6]
            else :
                sel_vars_df["type"] = fn[:-5]

        #loadfactor = GetLoadFactor(fn, f, lumi, year) ???
        loadfactor = GetLoadFactor(fn, lumi, year)
        n_yield.append(loadfactor*npass)
        print(loadfactor*npass)

        print("loadfactor : ", loadfactor)
        print("nyield : ", loadfactor*npass)
        print("npass : ", npass)
        
        #multiplying the event weight by the cross sectional weight 
        sel_vars_df.loc[:,'weight'] *= loadfactor  
        
        vars_np = sel_vars_df.to_numpy()
        
        #have upper limit on n of signal to use 
        nevt_total = sel_vars_df.index.get_level_values(0).nunique() #get the total npass that can enter the bdt 
        sig_evts.append(nevt_total)
        if not isTrainData:
            if isSignal:
                nevt = min(nevt_total, maxsigevt) #possibility of minimizing amount of signal 
                #nevt = min(nevt_total, min(sig_evts)) #equalize signal 

            else :
                nevt = nevt_total

        print("  {} events in file, {} are used".format(nevt_total, nevt))
        weights.add_row([fn, loadfactor, nevt, loadfactor*nevt])

        vars_np = vars_np[:nevt] 
        vtx_np = np.vstack([vtx_np, vars_np])
        
    print(weights)
    return vtx_np, n_yield, n_pass


def GetQCD(fns, isSignal, cut="", lumi=59823, maxsigevt=1000, isTrainData=False, year="2018"):
    assert(not (isSignal and isTrainData))
    ## important : have to change this to match the number of variables wish to load    
    vtx_np = np.array([]).reshape(0,24)
    for fn in fns:
        print("Loading sample {}...".format(fn))
        #f = uproot.open(fndir+fn+'.root')
        f = uproot.open(fndir_remote+fn+'.root')

        #loadfactor = GetBkgLoadFactor(fn, f, lumi, year) ??? 
        loadfactor = GetBkgLoadFactor(fn, lumi, year)
        f = f["mfvMiniTree_Standard/t"]
        if len(f['event'].array())==0:
          print( "no events!!!")
          continue
        
        vars_df = ak.to_dataframe(f.arrays(filter_name=var_from_tree, library="ak")) 
        new_vars_df = vars_df.query("weight > 0")

        new_vars_df = new_vars_df.query("leading_leppasstrigpt_inSV == 1 & leading_lephltmatched_inSV == 1")
        new_vars_df = new_vars_df[ (new_vars_df["leading_lepeta_inSV"].abs() < 2.4) ]
        new_vars_df = new_vars_df.query( " (leading_leptype_inSV == 0 & leading_lepID_inSV > 1) or (leading_leptype_inSV == 1 & leading_lepID_inSV > 3)" )

        new_vars_df = new_vars_df[ (new_vars_df["leading_lepjet_pairdr"]) > 0.4 ]

        new_vars_df["pass_reliso"] = new_vars_df.apply(_conditions, axis=1)
        new_vars_df = new_vars_df.query("pass_reliso == True")
    

        #get mass for signal; for bkg -- assign random mass 
        mass_label = ["0200", "0300", "0400", "0600", "0800", "1000", "1200", "1400", "1600", "1800"]

        mass = random.choices(mass_label, k = new_vars_df.shape[0])
        new_vars_df["mass"] = mass
        new_vars_df["weight"] *= loadfactor
        new_vars_df["type"] = "qcd"

        #convert dataframe to numpy;
        # then append to total numpy array 
        vars_np = new_vars_df.to_numpy()
        nevt_total = len(vars_np)
        if not isTrainData:
            nevt=nevt_total

        print("  {} events in file, {} are used".format(nevt_total, nevt))
                
        vars_np = vars_np[:nevt]
        vtx_np = np.vstack([vtx_np, vars_np])

    return vtx_np



def importData(year, isMC, maxsigevt=1000):
    fn_s = list(fns_signal_ctau1)
    for fi in range(len(fn_s)):
        fn_s[fi]+= year
    fn_b = list(fns_bkg)
    for fi in range(len(fn_b)):
        fn_b[fi] += year
        
    fn_qcd = list(fns_qcd)
    for fi in range(len(fn_qcd)):
        fn_qcd[fi]+=year
    
    if year == "2018" :
        lumi = 59823.0
    elif year == "2017" :
        lumi = 41478.0
    elif year == "20161" :
        lumi = 19664.0
    elif year == "20162" :
        lumi = 16978.0 
    signal_np, signal_nyield, signal_npass = GetData(fn_s, True, lumi=lumi, maxsigevt=maxsigevt, isTrainData=False, year=year)
    bkg_np, bkg_nyield, bkg_npass = GetData(fn_b, False, lumi=lumi, maxsigevt=maxsigevt, isTrainData=False, year=year)
    qcd_np = GetQCD(fn_qcd, False, lumi=lumi, maxsigevt=maxsigevt, isTrainData=False, year=year)   
    sum_nyield = sum(signal_nyield) + sum(bkg_nyield) 
    
    sum_npass = sum(signal_npass) + sum(bkg_npass)
    sum_ratio = sum_npass/sum_nyield

    print("CHECK!", sum_npass, sum_nyield, sum_ratio)
    
    #want to equalize signal, so take the largest nyield and divide all nyields by it -> this is the new weight 
    x = np.vstack([signal_np, bkg_np])
    x_qcd = qcd_np
    
    num_sig = signal_np.shape[0]
    num_bkg = bkg_np.shape[0]
    num_qcd = qcd_np.shape[0]
    print("num sig : ", num_sig)
    print("num bkg : ", num_bkg)
    y = np.hstack([np.ones(num_sig), np.zeros(num_bkg)])
    y_qcd = np.zeros(num_qcd)
    
    #now that we have above in terms of numpy arrays --  time to convert back to dataframe 
    #need to get the order correct...
    data_columns = ['weight', 'ntracks', 'avgpt', 'leading_leppt_inSV', "leading_leptype_inSV", 'leading_lepiso_inSV', 'leading_lepID_inSV',
                   'leading_lepnsigmadxy_rescaled_inSV', 'leading_lepdxy_inSV', 'leading_lepdxyerr_inSV', 
                    'leading_lepeta_inSV', 'leading_lepphi_inSV',  'leading_lephltmatched_inSV', 'leading_leppasstrigpt_inSV', 'leading_jetlep_pairdr', 
                    'leading_jetpt_inSV', 'avgptnoleptk', 'bsbs2ddist', 'rescale_bs2derr', 'trackpairdravg', 'trackpairdrmax', 'pass_reliso', 'mass', 'type']
    
    x_df = pd.DataFrame(x, columns = data_columns)
    print(x_df)
    
    #checking that mass splitting between bkgs is even
    check_mass_splitting = False
    if (check_mass_splitting) 
        ttbar_df = x_df[x_df['type'].str.contains('ttbar')]

        thad_df = x_df[x_df['type'].str.contains('ttbar_had')]
        tsemi_df = x_df[x_df['type'].str.contains('ttbar_semilep')]
        tlep_df = x_df[x_df['type'].str.contains('ttbar_lep')]
        #print(tlep_df.query("BDT_score > 0.90 & ntracks > 3"))

        df_qcd = x_df[x_df['type'].str.contains('qcd')]

        df_dyjet = x_df[x_df['type'].str.contains('dyjet')]
        df_wjet = x_df[x_df['type'].str.contains('wjet')]
        df_wjet0j = x_df[x_df['type'].str.contains('wjetstolnu_0j')]
        df_wjet1j = x_df[x_df['type'].str.contains('wjetstolnu_1j')]
        df_wjet2j = x_df[x_df['type'].str.contains('wjetstolnu_2j')]

        searchfor = ['ww', 'wz', 'zz']
        df_diboson = x_df[x_df['type'].str.contains('|'.join(searchfor))]

        #now printing how much of each mass each bkg has : 
        print("ttbar (all) M200 :  ", ttbar_df.query("mass == '0200'").shape[0])
        print("ttbar (all) M300 :  ", ttbar_df.query("mass == '0300'").shape[0])
        print("ttbar (all) M400 :  ", ttbar_df.query("mass == '0400'").shape[0])
        print("ttbar (all) M600 :  ", ttbar_df.query("mass == '0600'").shape[0])
        print("ttbar (all) M800 :  ", ttbar_df.query("mass == '0800'").shape[0])
        print("ttbar (all) M1000 : ", ttbar_df.query("mass == '1000'").shape[0])
        print("ttbar (all) M1200 : ", ttbar_df.query("mass == '1200'").shape[0])
        print("ttbar (all) M1400 : ", ttbar_df.query("mass == '1400'").shape[0])
        print("ttbar (all) M1600 : ", ttbar_df.query("mass == '1600'").shape[0])
        print("ttbar (all) M1800 : ", ttbar_df.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("ttbar (had) M200 : ", thad_df.query("mass == '0200'").shape[0])
        print("ttbar (had) M300 : ", thad_df.query("mass == '0300'").shape[0])
        print("ttbar (had) M400 : ", thad_df.query("mass == '0400'").shape[0])
        print("ttbar (had) M600 : ", thad_df.query("mass == '0600'").shape[0])
        print("ttbar (had) M800 : ", thad_df.query("mass == '0800'").shape[0])
        print("ttbar (had) M1000 : ", thad_df.query("mass == '1000'").shape[0])
        print("ttbar (had) M1200 : ", thad_df.query("mass == '1200'").shape[0])
        print("ttbar (had) M1400 : ", thad_df.query("mass == '1400'").shape[0])
        print("ttbar (had) M1600 : ", thad_df.query("mass == '1600'").shape[0])
        print("ttbar (had) M1800 : ", thad_df.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("ttbar (semilep) M200 : ",  tsemi_df.query("mass == '0200'").shape[0])
        print("ttbar (semilep) M300 : ",  tsemi_df.query("mass == '0300'").shape[0])
        print("ttbar (semilep) M400 : ",  tsemi_df.query("mass == '0400'").shape[0])
        print("ttbar (semilep) M600 : ",  tsemi_df.query("mass == '0600'").shape[0])
        print("ttbar (semilep) M800 : ",  tsemi_df.query("mass == '0800'").shape[0])
        print("ttbar (semilep) M1000 : ", tsemi_df.query("mass == '1000'").shape[0])
        print("ttbar (semilep) M1200 : ", tsemi_df.query("mass == '1200'").shape[0])
        print("ttbar (semilep) M1400 : ", tsemi_df.query("mass == '1400'").shape[0])
        print("ttbar (semilep) M1600 : ", tsemi_df.query("mass == '1600'").shape[0])
        print("ttbar (semilep) M1800 : ", tsemi_df.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("ttbar (lep) M200 :  ", tlep_df.query("mass == '0200'").shape[0])
        print("ttbar (lep) M300 :  ", tlep_df.query("mass == '0300'").shape[0])
        print("ttbar (lep) M400 :  ", tlep_df.query("mass == '0400'").shape[0])
        print("ttbar (lep) M600 :  ", tlep_df.query("mass == '0600'").shape[0])
        print("ttbar (lep) M800 :  ", tlep_df.query("mass == '0800'").shape[0])
        print("ttbar (lep) M1000 : ", tlep_df.query("mass == '1000'").shape[0])
        print("ttbar (lep) M1200 : ", tlep_df.query("mass == '1200'").shape[0])
        print("ttbar (lep) M1400 : ", tlep_df.query("mass == '1400'").shape[0])
        print("ttbar (lep) M1600 : ", tlep_df.query("mass == '1600'").shape[0])
        print("ttbar (lep) M1800 : ", tlep_df.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("dyjet M200 :  ", df_dyjet.query("mass == '0200'").shape[0])
        print("dyjet M300 :  ", df_dyjet.query("mass == '0300'").shape[0])
        print("dyjet M400 :  ", df_dyjet.query("mass == '0400'").shape[0])
        print("dyjet M600 :  ", df_dyjet.query("mass == '0600'").shape[0])
        print("dyjet M800 :  ", df_dyjet.query("mass == '0800'").shape[0])
        print("dyjet M1000 : ", df_dyjet.query("mass == '1000'").shape[0])
        print("dyjet M1200 : ", df_dyjet.query("mass == '1200'").shape[0])
        print("dyjet M1400 : ", df_dyjet.query("mass == '1400'").shape[0])
        print("dyjet M1600 : ", df_dyjet.query("mass == '1600'").shape[0])
        print("dyjet M1800 : ", df_dyjet.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("wjet0j M200 :  ", df_wjet0j.query("mass == '0200'").shape[0])
        print("wjet0j M300 :  ", df_wjet0j.query("mass == '0300'").shape[0])
        print("wjet0j M400 :  ", df_wjet0j.query("mass == '0400'").shape[0])
        print("wjet0j M600 :  ", df_wjet0j.query("mass == '0600'").shape[0])
        print("wjet0j M800 :  ", df_wjet0j.query("mass == '0800'").shape[0])
        print("wjet0j M1000 : ", df_wjet0j.query("mass == '1000'").shape[0])
        print("wjet0j M1200 : ", df_wjet0j.query("mass == '1200'").shape[0])
        print("wjet0j M1400 : ", df_wjet0j.query("mass == '1400'").shape[0])
        print("wjet0j M1600 : ", df_wjet0j.query("mass == '1600'").shape[0])
        print("wjet0j M1800 : ", df_wjet0j.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("wjet1j M200 :  ", df_wjet1j.query("mass == '0200'").shape[0])
        print("wjet1j M300 :  ", df_wjet1j.query("mass == '0300'").shape[0])
        print("wjet1j M400 :  ", df_wjet1j.query("mass == '0400'").shape[0])
        print("wjet1j M600 :  ", df_wjet1j.query("mass == '0600'").shape[0])
        print("wjet1j M800 :  ", df_wjet1j.query("mass == '0800'").shape[0])
        print("wjet1j M1000 : ", df_wjet1j.query("mass == '1000'").shape[0])
        print("wjet1j M1200 : ", df_wjet1j.query("mass == '1200'").shape[0])
        print("wjet1j M1400 : ", df_wjet1j.query("mass == '1400'").shape[0])
        print("wjet1j M1600 : ", df_wjet1j.query("mass == '1600'").shape[0])
        print("wjet1j M1800 : ", df_wjet1j.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("wjet2j M200 :  ", df_wjet2j.query("mass == '0200'").shape[0])
        print("wjet2j M300 :  ", df_wjet2j.query("mass == '0300'").shape[0])
        print("wjet2j M400 :  ", df_wjet2j.query("mass == '0400'").shape[0])
        print("wjet2j M600 :  ", df_wjet2j.query("mass == '0600'").shape[0])
        print("wjet2j M800 :  ", df_wjet2j.query("mass == '0800'").shape[0])
        print("wjet2j M1000 : ", df_wjet2j.query("mass == '1000'").shape[0])
        print("wjet2j M1200 : ", df_wjet2j.query("mass == '1200'").shape[0])
        print("wjet2j M1400 : ", df_wjet2j.query("mass == '1400'").shape[0])
        print("wjet2j M1600 : ", df_wjet2j.query("mass == '1600'").shape[0])
        print("wjet2j M1800 : ", df_wjet2j.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
        
        print("diboson M200 :  ", df_diboson.query("mass == '0200'").shape[0])
        print("diboson M300 :  ", df_diboson.query("mass == '0300'").shape[0])
        print("diboson M400 :  ", df_diboson.query("mass == '0400'").shape[0])
        print("diboson M600 :  ", df_diboson.query("mass == '0600'").shape[0])
        print("diboson M800 :  ", df_diboson.query("mass == '0800'").shape[0])
        print("diboson M1000 : ", df_diboson.query("mass == '1000'").shape[0])
        print("diboson M1200 : ", df_diboson.query("mass == '1200'").shape[0])
        print("diboson M1400 : ", df_diboson.query("mass == '1400'").shape[0])
        print("diboson M1600 : ", df_diboson.query("mass == '1600'").shape[0])
        print("diboson M1800 : ", df_diboson.query("mass == '1800'").shape[0])
        print('-------------------------------------------------------------')
    
    x_df["pertk_bs2derr"] = x_df["rescale_bs2derr"]*(x_df["ntracks"].pow(1./2))

    y_df = pd.DataFrame(y, columns=["label"])

    xqcd_df = pd.DataFrame(x_qcd, columns = data_columns)
    xqcd_df["pertk_bs2derr"] = xqcd_df["rescale_bs2derr"]*(xqcd_df["ntracks"].pow(1./2))

    yqcd_df = pd.DataFrame(y_qcd, columns=["label"])
    
    ## full data is all of signal and bkg combined -- still needs to be shuffled, 
    ## but includes : features to train on, label, weights, mass, and bs2ddist 
    full_data = pd.concat([x_df, y_df], axis=1, join="inner")
    full_qcd = pd.concat([xqcd_df, yqcd_df], axis=1, join='inner')
    
    # add the year 
    full_data["year"] = year
    full_qcd["year"] = year

    return full_data, sum(signal_npass), sum(bkg_npass), sum_ratio, full_qcd
