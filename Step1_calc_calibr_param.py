# -*- coding: utf-8 -*-
"""
Created on Monday December 15 16:16:09 2025
@author: Iliya Serkyov Bourns Electronics GmbH
"""
import numpy as np
import traceback
import ujson
from optimization_code import optimize_fft_harmonics
from scipy.interpolate import interp1d
import warnings
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")

script_path = Path(__file__)

__S1_version__  = "1.0.0"
__S1_latest_update__= datetime.fromtimestamp(script_path.stat().st_mtime).strftime('%b %d, %Y at %H:%M')

ERROR_CODES_BY_INT = {
    0: {
        "name": "NO_ERROR_CALIBRATION_SUCCESS",
        "message": "Calibration completed successfully! No Errors!"
    },
    1: {
        "name": "ERROR_MEASUREMENT_RANGE_NOT_SUFFICIENT",
        "message": "Please provide at least 360 deg measurement data"
    },
    2: {
        "name": "ERROR_CALIBRATION_ALGORITHM_FAILED",
        "message": "Calibration algorithm failed. Please try again with lower rotation speed data."
    },
    3: {
        "name": "ERROR_INVALID_INPUT_FILE_PATH",
        "message": "The provided input path is not correct. Please provide .json data."
    },
    4: {
        "name": "ERROR_INVALID_INPUT_FILE_FORMAT",
        "message": "The provided input data format is not correct. "
    },
    5: {
        "name": "ERROR_INVALID_REFERENCE_ANGLE_OR_SENSOR_ANGLE_DIRECTION",
        "message": "Reference angle direction is opposite to the sensor angle direction."
    },
    6: {
        "name": "ERROR_UNKNOWN_EXCEPTION",
        "message": "An unexpected exception occurred."
    }
}


def find_first_zero_crossing(x_list, y_list):
    for i in range(1, len(y_list)):
        if y_list[i - 1] * y_list[i] <= 0:
            return i - 1
    return None


def convert_to_unsigned_8_bit_integer(number):
    if number < 0:
        number += 256
    return number & 0xFF


def find_first_and_last_indices_within_range(x_list, y_list):
    zero_crossing_index = find_first_zero_crossing(x_list, y_list)
    if zero_crossing_index is None:
        return None, None

    threshold_x = x_list[zero_crossing_index] + 360
    indices_within_range = [i for i, x in enumerate(x_list) if x <= threshold_x]

    last_index = indices_within_range[-1] if indices_within_range else None

    return zero_crossing_index, last_index


def commonize_x_axis(x_adc_x, x_adc_y, adc_x, adc_y):
   
    x_rsmp_adc = np.linspace(max(min(x_adc_x), min(x_adc_y)), min(max(x_adc_x), max(x_adc_y)), num=int(len(x_adc_y)))
    
    sorted_indices1 = np.argsort(x_adc_x)
    x_adc_x_sorted = x_adc_x[sorted_indices1]
    adc_x_sorted = adc_x[sorted_indices1]
    
    sorted_indices2 = np.argsort(x_adc_y)
    x_adc_y_sorted = x_adc_y[sorted_indices2]
    adc_y_sorted = adc_y[sorted_indices2]
    
    # 'kind=3' or 'cubic' specifies the 3rd order polynomial
    adc_x_resampled = interp1d(x_adc_x_sorted, adc_x_sorted, kind='cubic')(x_rsmp_adc)
    adc_y_resampled = interp1d(x_adc_y_sorted, adc_y_sorted, kind='cubic')(x_rsmp_adc)

    return x_rsmp_adc, adc_x_resampled, adc_y_resampled


def get_adc_range(adc_x, adc_y):
    vector_l = np.sqrt(adc_x**2 + adc_y**2)
    
    if any(v >= 29028 for v in vector_l):
        return 'medium', 2, 1.75 * 0.001
    else:
        return 'small', 1, 0.87 * 0.001
        
    
def check_ref_angle(x):
    
    if abs(x[-1] - x[0]) < 359:
        error_code = 0
    else:
        error_code = 1
        
    return error_code


def check_angle_direction(adc, x_common):
    # Take at most the first 50 points safely
    segment_adc = adc[:50]
    segment_x = x_common[:50]
    
    # Guard clause: numpy gradient requires at least 2 elements
    if len(segment_adc) < 2 or len(segment_x) < 2:
        return 5  # Return error code 5 instead of crashing
        
    if all(np.gradient(segment_adc) * np.gradient(segment_x)) > 0:
        error_code = 0
    else:
        error_code = 5
        
    return error_code


def signed16_to_unsigned16(signed_val):
    if not -32768 <= signed_val <= 32767:
        raise ValueError("Input must be a valid 16-bit signed integer (-32768 to 32767)")
    
    return signed_val & 0xFFFF


def unsigned_to_signed_16bit(values):
    arr = np.asarray(values, dtype=np.uint16)
    arr = arr.view(np.int16)
    return arr


def load_and_format_json_np(json_path, raw_json, direction, inductive_ICs):
    # -------------------------------------------------
    # LOAD JSON (FAST PATH)
    # -------------------------------------------------
    if not raw_json:
        print ('Raw json not available! Loading json!')
        with open(json_path, "rb") as f:
            raw_json = ujson.loads(f.read())
    else:
        raw = raw_json

    # -------------------------------------------------
    # EXTRACT ASU DATA (no copies yet)
    # -------------------------------------------------

    data = np.asarray(raw["log"]["daq"]["asu"][direction])
    signal_id = data[:, 0]
    
    if inductive_ICs == 2:
        
        COLS = {
            "itr_cnt": 0,
            "time": 1,
            "ref_angle_is": 2,
            "ref_angle_os": 3,
            "ind_1": 4,
            "ind_2": 5
        }
    elif inductive_ICs ==1:
        COLS = {
            "itr_cnt": 0,
            "time": 1,
            "ref_angle_is": 2,
            "ref_angle_os": 3,
            "ind_1": 4,
        }
    else:
        COLS = {
            "itr_cnt": 0,
            "time": 1,
            "ref_angle_is": 2,
            "ref_angle_os": 3,
            "ind_1": 4,
            "ind_2": 5
        }
        
    signal_map = {
        1: "adc1_x",
        2: "adc1_y",
        3: "adc2_x",
        4: "adc2_y"
    }

    out = {}
    for sid, name in signal_map.items():
        rows = data[signal_id == sid]
        out[name] = {k: rows[:, v] for k, v in COLS.items()}

    return out, raw


def calc_calib_working_reg(json_path, raw_json, direction, inductive_ICs):
    try:

        ic_dict = {}
        error_code = 0
        
        sig, raw_json = load_and_format_json_np(json_path, raw_json, direction, inductive_ICs)
        
        
        if inductive_ICs == 2:
        
            data = [
                [
                    sig["adc1_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_x"]["ind_1"]),
                    sig["adc1_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_y"]["ind_1"]),
                    sig["adc2_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_x"]["ind_1"]),
                    sig["adc2_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_y"]["ind_1"])
                ],
                [
                    sig["adc1_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_x"]["ind_2"]),
                    sig["adc1_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_y"]["ind_2"]),
                    sig["adc2_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_x"]["ind_2"]),
                    sig["adc2_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_y"]["ind_2"])
                ]
            ]
                
        elif inductive_ICs == 1:
            data = [
                [
                    sig["adc1_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_x"]["ind_1"]),
                    sig["adc1_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_y"]["ind_1"]),
                    sig["adc2_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_x"]["ind_1"]),
                    sig["adc2_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_y"]["ind_1"])
                ]
            ]
        else:
            data = [
                [
                    sig["adc1_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_x"]["ind_1"]),
                    sig["adc1_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_y"]["ind_1"]),
                    sig["adc2_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_x"]["ind_1"]),
                    sig["adc2_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_y"]["ind_1"])
                ],
                [
                    sig["adc1_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_x"]["ind_2"]),
                    sig["adc1_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc1_y"]["ind_2"]),
                    sig["adc2_x"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_x"]["ind_2"]),
                    sig["adc2_y"]["ref_angle_is"],
                    unsigned_to_signed_16bit(sig["adc2_y"]["ind_2"])
                ]
            ]
            
        for ic_n in range(inductive_ICs):
            
            IC = ic_n
            adc_dict_final = {}
            x_temp = np.array(data[ic_n][0])
            
            # 1. Determine direction using the overall trend to avoid noise issues
            is_increasing = x_temp[-1] > x_temp[0]
            
            
            # Determine total angular span
            x_span = abs(x_temp[-1] - x_temp[0])
            
            # Select cut length based on your specified span ranges
            if 370 <= x_span < 410:
                cut_angle = 360
            elif 410 <= x_span <= 800:
                cut_angle = 720
            elif x_span > 800:
                cut_angle = 720  # or 360 depending on preference for >800, keeping 720 safely mapped
            else:
                raise ValueError(f"X-axis span too short: {x_span:.1f}°")
            
            
            try:
                if is_increasing:
                    # Start at the first point >= 20
                    idx1_candidates = np.where(x_temp >= 20)[0]
                    if len(idx1_candidates) == 0: raise ValueError("No data >= 20")
                    idx1 = idx1_candidates[0]
                    
                    # Grab a rough raw window slightly larger than 360 to feed commonize_x_axis safely
                    target_val = x_temp[idx1] + cut_angle + 10.0
                    idx2_candidates = np.where(x_temp >= target_val)[0]
                    if len(idx2_candidates) == 0:
                        idx2 = len(x_temp)
                    else:
                        idx2 = idx2_candidates[0] + 1
                else: # Decreasing
                    start_angle = 20 + cut_angle
                    
                    idx1_candidates = np.where(x_temp <= start_angle)[0]
                    if len(idx1_candidates) == 0: raise ValueError("No data for decreasing start")
                    idx1 = idx1_candidates[0]
                    
                    target_val = 20 - 10.0
                    idx2_candidates = np.where(x_temp <= target_val)[0]
                    if len(idx2_candidates) == 0:
                        idx2 = len(x_temp)
                    else:
                        idx2 = idx2_candidates[0] + 1
                        
                if idx1 >= idx2:
                    idx1, idx2 = min(idx1, idx2), max(idx1, idx2)
                    
            except (IndexError, ValueError):
                error_code = 5
                return {}, raw_json, error_code

            # 360 deg cut data
            ic_data = data[ic_n]
            x1_all = np.array(ic_data[0])[idx1:idx2]
            adc_x1_all = np.array(ic_data[1])[idx1:idx2]
            x2_all = np.array(ic_data[2])[idx1:idx2]
            adc_y1_all = np.array(ic_data[3])[idx1:idx2]
            
            x3_all = np.array(ic_data[4])[idx1:idx2]
            adc_x2_all = np.array(ic_data[5])[idx1:idx2]
            x4_all = np.array(ic_data[6])[idx1:idx2]
            adc_y2_all = np.array(ic_data[7])[idx1:idx2]

            # print("\n" + "=" * 80)
            # print(f"截取区间: idx1={idx1}, idx2={idx2}, 数据总长度: {len(x1_all)}")
            # print("-" * 80)
            # # 打印前 5 个点和后 5 个点，看看首尾是否对齐
            # print(f"X1 参考角(°)  (Head): {np.round(x1_all[:5], 3)} ... (Tail): {np.round(x1_all[-5:], 3)}")
            # print(f"ADC1_X 原始值  (Head): {np.round(adc_x1_all[:5], 1)} ... (Tail): {np.round(adc_x1_all[-5:], 1)}")
            # print(f"X2 参考角(°)  (Head): {np.round(x2_all[:5], 3)} ... (Tail): {np.round(x2_all[-5:], 3)}")
            # print(f"ADC1_Y 原始值  (Head): {np.round(adc_y1_all[:5], 1)} ... (Tail): {np.round(adc_y1_all[-5:], 1)}")
            # print("-" * 80)
            # print(f"X3 参考角(°)  (Head): {np.round(x3_all[:5], 3)} ... (Tail): {np.round(x3_all[-5:], 3)}")
            # print(f"ADC2_X 原始值  (Head): {np.round(adc_x2_all[:5], 1)} ... (Tail): {np.round(adc_x2_all[-5:], 1)}")
            # print(f"X4 参考角(°)  (Head): {np.round(x4_all[:5], 3)} ... (Tail): {np.round(x4_all[-5:], 3)}")
            # print(f"ADC2_Y 原始值  (Head): {np.round(adc_y2_all[:5], 1)} ... (Tail): {np.round(adc_y2_all[-5:], 1)}")
            # print("=" * 80 + "\n")

            for adc in ['ADC1', 'ADC2']:
                if adc == 'ADC1':
                    x1 = x1_all
                    x2 = x2_all
                    adc_x = adc_x1_all
                    adc_y = adc_y1_all
                    WINGS = 12
                    
                else:
                    x1 = x3_all
                    x2 = x4_all
                    adc_x = adc_x2_all
                    adc_y = adc_y2_all
                    WINGS = 8
                
                adc_dict = {
                    'ADC': f'{adc}',
                    'DC_ADC_X': None,
                    'DC_ADC_Y': None,
                    'GAIN_Y': None,
                    'ORTO_Y': None,
                    'adc_range': None,
                    'fft_p2p_sum': None
                }
                
                # 2. Interpolate first onto a clean uniform grid
                x_resampled, adc_x_resampled, adc_y_resampled = commonize_x_axis(x1, x2, adc_x, adc_y)
                
                # 3. Slice EXACTLY 360 degrees safely using absolute boundaries
                start_val_resampled = x_resampled[0] if is_increasing else x_resampled[-1]
                
                if is_increasing:
                    target_end_angle = start_val_resampled + cut_angle
                    mask = (x_resampled >= start_val_resampled) & (x_resampled <= target_end_angle)
                else:
                    target_end_angle = start_val_resampled - cut_angle
                    mask = (x_resampled >= target_end_angle) & (x_resampled <= start_val_resampled)
                
                x_resampled = x_resampled[mask]
                adc_x = adc_x_resampled[mask]
                adc_y = adc_y_resampled[mask]
                
                error_code = check_angle_direction(adc_x, x_resampled)
                if error_code != 0:
                    print('error here')
                    return {}, raw_json, error_code
                        
                adc_range, range_factor, adc_vtg = get_adc_range(adc_x, adc_y)
                
                adc_X_mean_init = -int(round(np.mean(adc_x), 0))                # average over 360 deg
                adc_Y_mean_init = -int(round(np.mean(adc_y), 0))                # average over 360 deg 
                
                init_guess = [
                    adc_X_mean_init,      # adc_x sin dc offset
                    adc_Y_mean_init,      # adc_y cos dc offset
                    0,
                    0
                ]
                
                result = optimize_fft_harmonics(
                    x_resampled,
                    adc_x,
                    adc_y,
                    WINGS,
                    initial_guess=init_guess
                )

                # print("\n" + "=" * 60)
                # print(f"⚙️  优化完成: IC{IC + 1} - {adc} (极对数 WINGS={WINGS})")
                # print("-" * 60)
                # print(f"  初始猜测 (init_guess) : {init_guess}")
                # print(f"  计算得到 DC_ADC_X     : {result['sin_dc']}")
                # print(f"  计算得到 DC_ADC_Y     : {result['cos_dc']}")
                # print(f"  计算得到 GAIN_Y       : {result['cos_ampl']}")
                # print(f"  计算得到 ORTO_Y       : {result['cos_orto']}")
                # print(f"  FFT谐波残差(Sum)      : {result['fft_harmonics_sum']:.6f}")
                # print(f"  优化器状态 (Success)  : {result['success']}")
                # print("=" * 60 + "\n")

                # Store results in ADC dictionary
                adc_dict['DC_ADC_X']         = signed16_to_unsigned16(result['sin_dc'])
                adc_dict['DC_ADC_Y']         = signed16_to_unsigned16(result['cos_dc'])
                adc_dict['GAIN_Y']           = convert_to_unsigned_8_bit_integer(result['cos_ampl'])
                adc_dict['ORTO_Y']           = convert_to_unsigned_8_bit_integer(result['cos_orto'])
                
                adc_dict['adc_range']        = adc_range
                adc_dict['fft_p2p_sum']      = result['fft_harmonics_sum']*2
                adc_dict['success']          = result['success']
                
                adc_dict_final[f'{adc}']     = adc_dict
                
                ic_dict[f'IC{IC+1}'] = adc_dict_final
                
                if not adc_dict['success']:
                    
                    error_code = 2
                    return {}, raw_json , error_code
            
        error_code = 0
        
        return ic_dict, raw_json , error_code
    
    
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        traceback.print_exc()
        error_code = 6

        return {}, raw_json, error_code
      
        