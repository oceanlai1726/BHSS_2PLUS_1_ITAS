# -*- coding: utf-8 -*-
"""
Created on Mon January 19 10:16:09 2026
@author: Iliya Serkyov Bourns Electronics GmbH
"""
#import time
#start_time = time.time()
import json
import os
from Step1_calc_calibr_param       import calc_calib_working_reg
from Step2_virtually_calibrate_asu import perform_virtual_calib_asu
from Step3_calc_asu_performance    import calculate_asu_performance
from Step4_calc_tsu_performance    import calculate_tsu_performance
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
import numpy as np

path = r'C:\Users\iliyas\Desktop\BHSS_errors\Error_3'

def perform_FFT(x, y):
    x, y = np.asarray(x), np.asarray(y)
    N = len(y)
    fs = 1.0 / np.mean(np.diff(x))
    T = 1.0 / fs
    yf = fft(y)
    xf = fftfreq(N, T)[:N // 2]
    x_360 = np.array([360 / f if f != 0 else 0 for f in xf])
    return x_360, yf, xf


def find_data(path):
    files = []
    for r, d, f in os.walk(path):
        for file in f:
            #print(file)  # Debug: see what filenames are actually found
            if file.endswith('.json'):  # and ('NegDir' in file )
                files.append(os.path.join(r, file))
    return files


def process_ic_averages(dict1, dict2):
    """
    1. Extracts 4 specific keys.
    2. Converts unsigned -> signed.
    3. Averages the signed values.
    4. Converts average back to unsigned based on bit-width.
    """
    config = {
        'DC_ADC_X': 16,
        'DC_ADC_Y': 16,
        'GAIN_Y': 8,
        'ORTO_Y': 8
    }

    def to_signed(val, bits):
        val = int(val)
        threshold = 1 << (bits - 1)
        offset = 1 << bits
        return val - offset if val >= threshold else val

    def to_unsigned(val, bits):
        # Round the average to nearest integer before converting back
        val = round(val)
        offset = 1 << bits
        # If the signed value is negative, wrap it back to the top of the unsigned range
        return (val + offset) % offset

    avg_dict = {}

    for ic in ['IC1', 'IC2']:
        avg_dict[ic] = {}
        for adc in ['ADC1', 'ADC2']:
            avg_dict[ic][adc] = {}
            
            for key, bits in config.items():
                try:
                    # 1. Get raw unsigned values
                    u_val1 = dict1[ic][adc][key]
                    u_val2 = dict2[ic][adc][key]
                    
                    # 2. Convert to signed
                    s_val1 = to_signed(u_val1, bits)
                    s_val2 = to_signed(u_val2, bits)
                    
                    # 3. Calculate signed average
                    signed_avg = round((s_val1 + s_val2) / 2,0)
                    
                    # 4. Convert back to unsigned
                    avg_dict[ic][adc][key] = to_unsigned(signed_avg, bits)
                    
                except KeyError:
                    avg_dict[ic][adc][key] = None
                except (ValueError, TypeError):
                    avg_dict[ic][adc][key] = "Error"
                
    return avg_dict


files = find_data(path)

all_results = []
fig, ax = plt.subplots(7, 2, sharey=False, sharex=True,  figsize=(18,15))
fig_fft, ax_fft = plt.subplots(2,3, sharey=False, sharex=True,  figsize=(18,15))
for file in files:
    # Step 1 - Calculate the ADC calibration parameters
    try:
        _, adc_dict_CW, raw_json1, error = calc_calib_working_reg(file, 'cw', inductive_ICs=2)   
        
        _, adc_dict_CCW, raw_json1, error = calc_calib_working_reg(file, 'ccw', inductive_ICs=2)  
    
    except:
        raw_json1['log']['calib_data']['exit code'] = 3030
    
    adc_dict = process_ic_averages( adc_dict_CW, adc_dict_CCW)
    
    #raw_json2 = write_custom_json_inplace(file, raw_json1, adc_dict)
    
    
    #Step 2 - Calculate the inductive Zero-Angle offsets and magnetic zero angle offset
    try:
        _, raw_json3, adc_dict  = perform_virtual_calib_asu (file, adc_dict, raw_json1, plot_results=True)  
                                                   
    except:
         raw_json3['log']['calib_data']['exit code'] = 3036
    
    # Step 3 - Calculate the ASU performance parameters
    try:
        _, raw_json4, df_asu_tq_performance, df_asu_sas_performance = calculate_asu_performance(file, adc_dict, raw_json3, plot_results=False)
    
    except:
        raw_json4['log']['calib_data']['exit code'] = 3036
    
    # Step 4 - Calculate the TSU performance parameters
    try:
        _, raw_json5, df_tsu_tq_performance = calculate_tsu_performance(file, raw_json4, plot_results=False)
    except:
        raw_json5['log']['calib_data']['exit code'] = 4030


    # ---------- COLLECT RESULTS ----------
    # Tag each dataframe so you know which file and which type it is
    df_asu_tq_performance["source_file"] = file
    df_asu_tq_performance["type"] = "ASU_TQ"
    
    df_asu_sas_performance["source_file"] = file
    df_asu_sas_performance["type"] = "ASU_SAS"
    
    df_tsu_tq_performance["source_file"] = file
    df_tsu_tq_performance["type"] = "TSU_TQ"
    
    # Store all in list
    all_results.append(df_asu_tq_performance)
    all_results.append(df_asu_sas_performance)
    all_results.append(df_tsu_tq_performance)
    
    # if any(df_asu_sas_performance) > 1:
    #     print (file)
    

    # if df_asu_sas_performance.loc[
    #         df_asu_sas_performance['parameter'] == 'asu_sa_xx_errabs',
    #         'max_error'
    #     ].iloc[0] > 1:
    #     print(f'SAS error {file}')

    
    #     range_min = 20
    #     range_max = 380
        
    #     df_ccw_calib = df_ccw_calib[(df_ccw_calib['Ref_IS'] >= range_min) & (df_ccw_calib['Ref_IS'] <= range_max) ]
    #     df_cw_calib = df_cw_calib[(df_cw_calib['Ref_IS'] >= range_min) & (df_cw_calib['Ref_IS'] <= range_max)]
        
    #     ax[0][0].set_title('IC1_Angl_1_before Zero-Angle  offset')
    #     ax[0][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_1_err_bfr'])
    #     ax[0][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_1_err_bfr'])
        
    #     ax[0][1].set_title('IC1_Angl_1_after Zero-Angle  offset')
    #     ax[0][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_1_err_aft'])
    #     ax[0][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_1_err_aft'])
        
        
    #     ax[1][0].set_title('IC1_Angl_2_before Zero-Angle  offset')
    #     ax[1][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_2_err_bfr'])
    #     ax[1][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_2_err_bfr'])
        
    #     ax[1][1].set_title('IC1_Angl_2_after Zero-Angle  offset')
    #     ax[1][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_2_err_aft'])
    #     ax[1][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_2_err_aft'])
        
    #     ax[2][0].set_title('IC2_Angl_1_before Zero-Angle  offset')
    #     ax[2][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_1_err_bfr'])
    #     ax[2][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_1_err_bfr'])
        
    #     ax[2][1].set_title('IC2_Angl_1_after Zero-Angle  offset')
    #     ax[2][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_1_err_aft'])
    #     ax[2][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_1_err_aft'])
        
    #     ax[3][0].set_title('IC2_Angl_2_before Zero-Angle  offset')
    #     ax[3][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_2_err_bfr'])
    #     ax[3][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_2_err_bfr'])
        
    #     ax[3][1].set_title('IC2_Angl_2_after Zero-Angle  offset')
    #     ax[3][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_2_err_aft'])
    #     ax[3][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_2_err_aft'])
        
        
    #     ax[4][0].set_title('IC1_T_ERROR after Zero-Angle offset')
    #     ax[4][0].plot(df_cw_calib['Ref_IS'], ((df_cw_calib['IC1_T_off']/65536*15/stiffness  \
    #                   + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2)
    #     ax[4][0].plot(df_ccw_calib['Ref_IS'], ((df_ccw_calib['IC1_T_off']/65536*15/stiffness  \
    #                  + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2)
    
    #     ax[4][1].set_title('IC2_T_ERROR after Zero-Angle  offset')
    #     ax[4][1].plot(df_cw_calib['Ref_IS'], ((df_cw_calib['IC2_T_off']/65536*15/stiffness \
    #                  + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2)
        
    #     ax[4][1].plot(df_ccw_calib['Ref_IS'], ((df_ccw_calib['IC2_T_off']/65536*15/stiffness  \
    #                   + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2)
        
    #     ax[5][0].set_title('SAS after Zero-Angle  offset')
    #     ax[5][0].plot(df_cw_calib['Ref_IS'],   df_cw_calib['SAS'])
    #     ax[5][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['SAS'])
        
    #     ax[5][1].set_title('SAS ERROR after Zero-Angle  offset')
    #     ax[5][1].plot(df_cw_calib['Ref_IS'],   df_cw_calib['SAS_err'])
    #     ax[5][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['SAS_err'])
        
    #     ax[6][0].set_title('SAS_K_factor after Zero-Angle  offset')
    #     ax[6][0].plot(df_cw_calib['Ref_IS'],   df_cw_calib['SAS_K_factor'])
    #     ax[6][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['SAS_K_factor'])
        
    #     ax[6][1].set_title('Hall IC ERROR after Zero-Angle  offset')
    #     #ax[6][1].plot(df_cw_calib['Ref_IS'],  df_cw_calib['M1_err_bfr'])
    #     #ax[6][1].plot(df_ccw_calib['Ref_IS'],  df_ccw_calib['M1_err_bfr'])
    #     ax[6][1].plot(df_cw_calib['Ref_IS'],  df_cw_calib['M1_err_aft'])
    #     ax[6][1].plot(df_ccw_calib['Ref_IS'],  df_ccw_calib['M1_err_aft'])
    
    #     fig.tight_layout()
    #else:
        #print (f'{file} NO ERROR')
    # # fft 30 deg 
    

    # flat_line_30 = df_cw_calib['IC1_AGL_1_err_aft']/65536
    # x_360_30, yf_30, _ = perform_FFT(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_1_err_aft'])
    # y_fft_30 = 2.0/len(flat_line_30)*np.abs(yf_30[0:len(flat_line_30)//2])
    # x_harmonic_30 =  [i for i in range(len(x_360_30))]
    
    # ax_fft[0][0].scatter(x_harmonic_30, y_fft_30, label = 'IC1 CW', marker ='x')
    
    # flat_line_30 = df_ccw_calib['IC1_AGL_1_err_aft']/65536
    # x_360_30, yf_30, _ = perform_FFT(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_1_err_aft'])
    # y_fft_30 = 2.0/len(flat_line_30)*np.abs(yf_30[0:len(flat_line_30)//2])
    # x_harmonic_30 =  [i for i in range(len(x_360_30))]
    
    # ax_fft[1][0].scatter(x_harmonic_30, y_fft_30, label = 'IC1 CCW', marker ='x')
    
    # flat_line_30 = df_cw_calib['IC2_AGL_1_err_aft']/65536
    # x_360_30, yf_30, _ = perform_FFT(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_1_err_aft'])
    # y_fft_30 = 2.0/len(flat_line_30)*np.abs(yf_30[0:len(flat_line_30)//2])
    # x_harmonic_30 =  [i for i in range(len(x_360_30))]
    
    # ax_fft[0][0].scatter(x_harmonic_30, y_fft_30, label = 'IC 2CW', marker ='x')
    
    # flat_line_30 = df_ccw_calib['IC2_AGL_1_err_aft']/65536
    # x_360_30, yf_30, _ = perform_FFT(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_1_err_aft'])
    # y_fft_30 = 2.0/len(flat_line_30)*np.abs(yf_30[0:len(flat_line_30)//2])
    # x_harmonic_30 =  [i for i in range(len(x_360_30))]
    
    # ax_fft[1][0].scatter(x_harmonic_30, y_fft_30, label = 'IC2 CCW', marker ='x')
    
    
    # # fft 45deg 
    # flat_line_45 = df_cw_calib['IC1_AGL_2_err_aft']/65536
    # x_360_45, yf_45, _ = perform_FFT(df_cw_calib['Ref_OS'], df_cw_calib['IC1_AGL_2_err_aft'])
    # y_fft_45 = 2.0/len(flat_line_45)*np.abs(yf_45[0:len(flat_line_45)//2])
    # x_harmonic_45 =  [i for i in range(len(x_360_45))]
    
    # ax_fft[0][1].scatter(x_harmonic_45, y_fft_45, label = 'IC1 CW', marker ='x')
    
    # flat_line_45 = df_ccw_calib['IC1_AGL_2_err_aft']/65536
    # x_360_45, yf_45, _ = perform_FFT(df_ccw_calib['Ref_OS'], df_ccw_calib['IC1_AGL_2_err_aft'])
    # y_fft_45 = 2.0/len(flat_line_45)*np.abs(yf_45[0:len(flat_line_45)//2])
    # x_harmonic_45 =  [i for i in range(len(x_360_45))]
    
    # ax_fft[0][1].scatter(x_harmonic_45, y_fft_45, label = 'IC1 CCW', marker ='x')
    
    # flat_line_45 = df_cw_calib['IC2_AGL_2_err_aft']/65536
    # x_360_45, yf_45, _ = perform_FFT(df_cw_calib['Ref_OS'], df_cw_calib['IC2_AGL_2_err_aft'])
    # y_fft_45 = 2.0/len(flat_line_45)*np.abs(yf_45[0:len(flat_line_45)//2])
    # x_harmonic_45 =  [i for i in range(len(x_360_45))]
    
    # ax_fft[1][1].scatter(x_harmonic_45, y_fft_45, label = 'IC2 CW', marker ='x')
    
    # flat_line_45 = df_ccw_calib['IC2_AGL_2_err_aft']/65536
    # x_360_45, yf_45, _ = perform_FFT(df_ccw_calib['Ref_OS'], df_ccw_calib['IC2_AGL_2_err_aft'])
    # y_fft_45 = 2.0/len(flat_line_45)*np.abs(yf_45[0:len(flat_line_45)//2])
    # x_harmonic_45 =  [i for i in range(len(x_360_45))]
    
    # ax_fft[1][1].scatter(x_harmonic_45, y_fft_45, label = 'IC2 CCW', marker ='x')
    

    # # fft torque
    # # x_360_t, yf_t , xf = perform_FFT(ic_torque)
    
    # # y_fft_t = 2/len(ic_torque)*np.abs(yf_t[0:len(yf_t)//2])
    # # x_harmonic_t =  [i for i in range(len(x_360_t))]
    # # ax_fft[2].scatter()
    
    # t1_cw = ((df_cw_calib['IC1_T_off']/65536*15/stiffness  \
    #               + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2
    
    # flat_line_t = t1_cw
    # x_360_t, yf_t , _ = perform_FFT(df_cw_calib['Ref_IS'],  t1_cw)
    # y_fft_t = 2.0/len(flat_line_t)*np.abs(yf_t[0:len(flat_line_t)//2])
    # x_harmonic_t =  [i for i in range(len(x_360_t))]
    
    # ax_fft[0][2].scatter(x_harmonic_t, y_fft_t, label = 'IC1 CW', marker ='x')
    
    # t1_ccw = ((df_ccw_calib['IC1_T_off']/65536*15/stiffness  \
    #               + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2
    
    # flat_line_t = t1_ccw
    # x_360_t, yf_t, _ = perform_FFT(df_ccw_calib['Ref_OS'], t1_ccw)
    # y_fft_t = 2.0/len(flat_line_t)*np.abs(yf_t[0:len(flat_line_t)//2])
    # x_harmonic_t =  [i for i in range(len(x_360_t))]
    
    # ax_fft[0][2].scatter(x_harmonic_t, y_fft_t,  label = 'IC1 CCW', marker ='x')
    
    # t2_cw = ((df_cw_calib['IC2_T_off']/65536*15/stiffness  \
    #               + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2
        
    # flat_line_t = t2_cw
    # x_360_t, yf_t, _ = perform_FFT(df_cw_calib['Ref_OS'], t2_cw)
    # y_fft_t = 2.0/len(flat_line_t)*np.abs(yf_t[0:len(flat_line_t)//2])
    # x_harmonic_t =  [i for i in range(len(x_360_t))]
    
    # ax_fft[1][2].scatter(x_harmonic_t, y_fft_t, label = 'IC2 CW', marker ='x')
    
    # t2_ccw = ((df_ccw_calib['IC2_T_off']/65536*15/stiffness  \
    #               + 15/stiffness/2)%(15/stiffness)) - 15/stiffness/2
    
    # flat_line_t = t2_ccw
    # x_360_t, yf_t, _ = perform_FFT(df_ccw_calib['Ref_OS'], t2_ccw)
    # y_fft_t = 2.0/len(flat_line_45)*np.abs(yf_t[0:len(flat_line_t)//2])
    # x_harmonic_t =  [i for i in range(len(x_360_t))]
    
    # ax_fft[1][2].scatter(x_harmonic_t, y_fft_t, label = 'IC2 CCW', marker ='x')
    
    # fig_fft.tight_layout()
# ---------- FINAL CONCAT ----------

big_df = pd.concat(all_results, ignore_index=True)

big_df["unique_id"] = big_df["type"] + "_" + big_df["source_file"]

# Set index to source_file and pivot columns by type
wide_df = big_df.pivot_table(
    index="source_file",
    columns="type",
    aggfunc="first"   # no aggregation needed
)

# Flatten multiindex columns
wide_df.columns = [f"{col2}_{col1}" for col1, col2 in wide_df.columns]

wide_df = wide_df.reset_index()

# with open(json_in, 'w', encoding='utf-8') as f:
#     json.dump(raw_json4, f, indent=3)
    
# end_time = time.time()
# calibration_time = end_time - start_time
#print(f"Time taken to run the loop: {calibration_time} seconds")
