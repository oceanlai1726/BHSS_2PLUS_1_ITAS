# -*- coding: utf-8 -*-
"""
Created on Monday December 15 16:16:09 2025
@author: Iliya Serkyov Bourns Electronics GmbH
"""
import numpy as np
import traceback
import ujson
import pandas as pd
import warnings
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")

script_path = Path(__file__)

__S2_version__  = "1.1.0"
__S2_latest_update__= datetime.fromtimestamp(script_path.stat().st_mtime).strftime('%b %d, %Y at %H:%M')


def load_and_format_json(raw_data, direction):
    data_raw = raw_data["log"]["daq"]["asu"][direction]
    headers = raw_data["log"]["daq"]["asu"]["header"]

    if isinstance(data_raw, str):
        data = ujson.loads(data_raw)
    else:
        data = data_raw

    df = pd.DataFrame(data, columns=headers[:len(data[0])])

    # Normalize signal ONLY if it exists (newer logs)
    if "signal" in df.columns:
        df["signal"] = df["signal"].astype(str)

    return df


def wrap_int16(val):
    """Wraps values to signed 16-bit integer range (-32768 to 32767)."""
    return (val + 32768) % 65536 - 32768


def convert_u12_to_i12(series):

    series = series.astype(np.int16)
    
    return series.where(series < 2048, series - 4096)


def process_df_indices(df):
    #df = df.copy()

    # --------------------------------------------------
    # 1. Split mag_1 meaning based on itr_cnt
    # --------------------------------------------------
    df["M1"] = np.where(
        df["itr_cnt"].isin([0, 2, 4]),
        df["mag_1"],
        np.nan
    )

    df["M1_vector_len"] = np.where(
        df["itr_cnt"].isin([1, 3]),
        df["mag_1"],
        np.nan
    )

    # --------------------------------------------------
    # 2. Convert ADC iterations to signed int16
    # --------------------------------------------------
    adc_mask = df['itr_cnt'].isin([1, 2, 3, 4])

    for col in ['ind_1', 'ind_2']:
        df.loc[adc_mask, col] = df.loc[adc_mask, col].astype(np.int16)

    # --------------------------------------------------
    # 3. Pivot ind_1 / ind_2 by itr_cnt
    # --------------------------------------------------
    pivoted = df.pivot(
        index='time',
        columns='itr_cnt',
        values=['ind_1', 'ind_2']
    )

    itr_map = {
        0: "T",
        1: "adc1_x",
        2: "adc1_y",
        3: "adc2_x",
        4: "adc2_y"
    }

    new_cols = []
    for val_col, itr_num in pivoted.columns:
        prefix = "IC1" if val_col == "ind_1" else "IC2"
        suffix = itr_map.get(int(itr_num), f"itr_{itr_num}")
        new_cols.append(f"{prefix}_{suffix}")

    pivoted.columns = new_cols

    # --------------------------------------------------
    # 4. Angles + magnitudes (first per time)
    # --------------------------------------------------
    meta = (
        df
        .assign(
            M1_tmp = np.where(df['itr_cnt'].isin([0]), df['mag_1'], np.nan),
            #M1v_tmp = np.where(df['itr_cnt'].isin([3]), df['mag_1'], np.nan),
        )
        .groupby('time', as_index=True)
        .agg(
            Ref_IS=('ref_angle_is', 'first'),
            Ref_OS=('ref_angle_os', 'first'),
            M1=('M1_tmp', 'first'),
            #M1_vector_len=('M1v_tmp', 'first')
        )
    )

    # --------------------------------------------------
    # 5. Final result
    # --------------------------------------------------
    result = meta.join(pivoted).reset_index()
    return result

def convert(obj):
    if isinstance(obj, dict):
        return {k: convert(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert(v) for v in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.generic):
        return obj.item()
    return obj


def interpolate_wrap_16bit(arr):

    arr = arr.astype(np.float32)

    mask = np.isnan(arr)
    if mask.any():
        idx = np.arange(arr.size)
        arr[mask] = np.interp(idx[mask], idx[~mask], arr[~mask])

    # wrap int16
    return ((arr + 32768) % 65536 - 32768).astype(np.int16)


def interpolate_df_data_optimized(df, torque_stiffness):

    #df2 = df.copy()
    # --------------------------------------------------
    # ADC columns
    # --------------------------------------------------

    adc_cols = [
        'IC1_adc1_x', 'IC1_adc1_y', 'IC1_adc2_x', 'IC1_adc2_y',
        'IC2_adc1_x', 'IC2_adc1_y', 'IC2_adc2_x', 'IC2_adc2_y'
    ]

    adc_cols = [c for c in adc_cols if c in df.columns]

    # --------------------------------------------------
    # 1. Fill gaps (safe interpolation)
    # --------------------------------------------------

    df[adc_cols] = (
        df[adc_cols]
        .interpolate(method='polynomial', order=3)
        .ffill()
        .bfill()
    )

    # --------------------------------------------------
    # 2. Calculate angles (atan2)
    # --------------------------------------------------

    df = calc_A1_A2(df, torque_stiffness)

    return df


def read_stiffness_from_json(json_path, raw_json):
    """
    Reads the JSON config and extracts torque stiffness for both ICs.
    """
    try:
        
        if not raw_json:
            print ('Raw json not available! Loading json!')
            with open(json_path, "rb") as f:
                raw_json = ujson.loads(f.read())
                raw = raw_json
        else:
            raw = raw_json
            
        # Accessing the setup path: config -> setup -> default_memory
        memory = raw['config']['setup']['default_memory']
        
        ic1_val = memory['ind1_regs'][17][2]
        ic2_val = memory['ind2_regs'][17][2]
        
        return {
            "IC1_stiffness": int(ic1_val),
            "IC2_stiffness": int(ic2_val)
        }, raw
        
    except (KeyError, IndexError, ValueError) as e:
        print(f"Error: Structure of JSON does not match expectations. {e}")
    
    return None, {}


def map_stiffness_to_float(u12_value):
    """
    1. Converts 12-bit unsigned to 12-bit signed.
    2. Maps 0 to 0.9.
    3. Scale: 1.0 change per 4096 counts (approx 0.1 per 409.6 counts).
    Resulting Range: ~0.4 to 1.4
    """
    # Step 1: Convert u12 to i12 (Signed 12-bit)
    # Range becomes -2048 to 2047
    if u12_value >= 2048:
        i12_value = u12_value - 4096
    else:
        i12_value = u12_value

    # Step 2: Apply the offset and scale
    # Base is 0.9. Every 409.6 counts adds 0.1 to the stiffness.
    mapped_val = 0.9 + (i12_value / 4096.0)
    
    return float(mapped_val)


def virtually_calibrate(adc_x, adc_y, calib_dict):
    
    dc_x = np.int16(np.uint16(calib_dict['DC_ADC_X']))
    dc_y = np.int16(np.uint16(calib_dict['DC_ADC_Y']))
    orto = np.int8(np.uint8(calib_dict['ORTO_Y']))
    gain = np.int8(np.uint8(calib_dict['GAIN_Y']))

    adc_x = np.asarray(adc_x, dtype=np.int16)
    adc_y = np.asarray(adc_y, dtype=np.int16)

    adc_x_aft_cal = adc_x + dc_x
    adc_y_aft_cal = (adc_y + dc_y) * (1 + gain / (2 ** 12)) - adc_x_aft_cal * orto / (2 ** 13)
    
    x_final = np.clip(adc_x_aft_cal, -32768, 32767).astype(np.int16)
    y_final = np.clip(adc_y_aft_cal, -32768, 32767).astype(np.int16)
    
    return x_final, y_final


def calc_df_calibrated(df, adc_dict, torque_stiffness):
    
    df_calib = pd.DataFrame(index=df.index)
    
    df_calib['Ref_IS']= df['Ref_IS']
    df_calib['Ref_OS']= df['Ref_OS']
    
    for ic in ["IC1", "IC2"]:
        for adc in ["adc1", "adc2"]:
            x, y = virtually_calibrate(
                df[f"{ic}_{adc}_x"],
                df[f"{ic}_{adc}_y"],
                adc_dict[ic][adc.upper()]  
            )
            df_calib[f"{ic}_{adc}_x"] = x
            df_calib[f"{ic}_{adc}_y"] = y

    # Pass the calibrated dataframe to the angle processor
    df_calib = calc_A1_A2(df_calib, torque_stiffness)

    # Ensure mag_A1 exists in the source df before copying
    if "M1" in df.columns:
        df_calib["M1"] = df["M1"]
    
    if "M1_vector_len" in df.columns:
        df_calib["M1_vector_len"] = df["M1_vector_len"]

    return df_calib


def calc_A1_A2 (df, torque_stiffness):                                  
    
    # 2. Process ICs in a loop to keep code DRY (Don't Repeat Yourself)
    for ic in ['IC1', 'IC2']:
        # Extract X and Y pairs as arrays
        x1, y1 = df[f'{ic}_adc1_x'].values, df[f'{ic}_adc1_y'].values
        x2, y2 = df[f'{ic}_adc2_x'].values, df[f'{ic}_adc2_y'].values

        # 3. Angle Calculation & Normalization
        ang1 = np.round((np.rad2deg(np.arctan2(y1, x1)) / 360 * 65536) % 65536, 0)    
        ang2 = np.round((np.rad2deg(np.arctan2(y2, x2)) / 360 * 65536) % 65536, 0)

        # 4. Torque Calculation (Example: T = A1*2 - A2*3) 
        t_raw = (ang1*2 - ang2*3 + 32768)%65536 - 32768

        # 5. Save back to DataFrame
        df[f'{ic}_calc_A1'] = ang1
        df[f'{ic}_calc_A2'] = ang2
        df[f'{ic}_calc_T']  = (t_raw*map_stiffness_to_float(torque_stiffness[f'{ic}_stiffness']))%65536 
    
    return df


def calc_zero(combined_df):
    
    abs_min = combined_df.min().min()
    abs_max = combined_df.max().max()   
    offset_signed = np.int16(-(abs_min + abs_max)/2)
    
    return offset_signed


def _clean_numpy(obj):
    """Recursively converts NumPy types to native Python types for fast JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _clean_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_numpy(item) for item in obj]
    return obj


def write_custom_json(json_path, raw_json, json_key, offset_list):
    """
    Updates registers 132 and 133 in an existing JSON structure without removing others.
    """

    # --- Get the existing register list ---
    registers = raw_json['log']['calib_data'].get(json_key, [])

    # --- Create a dictionary for easier lookup ---
    reg_dict = {r[0]: r for r in registers}

    # --- Update or insert registers 132 and 133 ---
    reg_dict["132"] = ["132", "angle_offset1_reg", str(offset_list[0])]
    reg_dict["133"] = ["133", "angle_offset2_reg", str(offset_list[1])]

    # --- Convert back to a list sorted by register number (optional, for consistency) ---
    updated_registers = sorted(reg_dict.values(), key=lambda x: int(x[0]))

    # --- Write the updated list back ---
    raw_json['log']['calib_data'][json_key] = updated_registers

    # --- Save to file using ujson, NumPy cleaning, and newline appending ---
    cleaned_data = _clean_numpy(raw_json)
    payload = (ujson.dumps(cleaned_data) + "\n").encode("utf-8")

    with open(json_path, 'wb') as f:
        f.write(payload)

    return raw_json


def write_magnetic_zero_angle_json(json_path, raw_json, json_key, magnetic_zero_angle):
    """
    Updates the magnetic zero angle in an existing JSON structure, overwriting 
    it if it already exists instead of creating duplicates. Handles missing keys safely.
    """

    # --- Ensure 'log' and 'calib_data' structures exist ---
    if 'log' not in raw_json:
        raw_json['log'] = {}
    if 'calib_data' not in raw_json['log']:
        raw_json['log']['calib_data'] = {}

    # --- Get the existing register list and filter out empty/malformed rows ---
    raw_registers = raw_json['log']['calib_data'].get(json_key, [])
    registers = [r for r in raw_registers if isinstance(r, (list, tuple)) and len(r) > 1]

    # --- Create a dictionary for easier lookup ---
    reg_dict = {r[1]: r for r in registers}

    # --- Update or insert the zero angle register using its unique name as the key ---
    # reg_dict["zero_angle_reg"] = ["5_1", "zero_angle_reg", str(magnetic_zero_angle)]
    reg_dict["page05_1"] = ["297", "page05_1", str(magnetic_zero_angle)]

    def safe_sort_key(x):
        try:
            return int(x[0])
        except (ValueError, TypeError, IndexError):
            return str(x[0]) if len(x) > 0 else ""

    # --- Convert back to a list sorted by register identifier ---
    updated_registers = sorted(reg_dict.values(), key=safe_sort_key)
    # --- Convert back to a list sorted by register number (optional, for consistency) ---
    # updated_registers = sorted(reg_dict.values(), key=lambda x: int(x[0]))

    # --- Write the updated list back ---
    raw_json['log']['calib_data'][json_key] = updated_registers

    # --- Save to file using text mode and ujson ---
    cleaned_data = _clean_numpy(raw_json)
    payload = ujson.dumps(cleaned_data) + "\n"

    with open(json_path, 'w', encoding='utf-8') as f:
        f.write(payload)

    return raw_json


def perform_virtual_calib_asu (json_path, adc_dict, raw_json, plot_results: False):
    
    print("\nSTART STEP 2")
    
    try:
        range_min = 20
        range_max = 380
        
        # readout the programmed stiffness parameter
        stiffness_dict, raw_json = read_stiffness_from_json(json_path, raw_json)
        
        # read the ASU json measurement data
        df_idx_cw = load_and_format_json(raw_json, 'cw')
        df_idx_ccw = load_and_format_json(raw_json, 'ccw')
        
        # decompose the ASU json measurement data
        df_sep_cw = process_df_indices(df_idx_cw)
        df_sep_ccw = process_df_indices(df_idx_ccw)
        
        # # interpolate the ASU json measurement data
        df_cw = interpolate_df_data_optimized(df_sep_cw, stiffness_dict)
        df_ccw = interpolate_df_data_optimized(df_sep_ccw, stiffness_dict)

        # # 1. 需要导出的关键列（根据你df实际列名，缺失的会自动跳过）
        # debug_cols = [
        #     "Ref_IS", "time",
        #     "IC1_adc1_x", "IC1_adc1_y", "IC2_adc1_x", "IC2_adc1_y",
        #     "IC1_adc2_x", "IC1_adc2_y", "IC2_adc2_x", "IC2_adc2_y",
        #     "IC1_calc_A1", "IC2_calc_A1", "IC1_calc_A2", "IC2_calc_A2",
        #     "M1", "M1_vector_len"
        # ]
        #
        # # 2. 阶段①：插值前的原始pivot（df_sep_cw / df_sep_ccw）
        # for tag, df in [("CW", df_sep_cw), ("CCW", df_sep_ccw)]:
        #     cols = [c for c in debug_cols if c in df.columns]
        #     df[cols].to_csv(f"./debug_sep_{tag.lower()}_RAW.csv", index=False)
        #     print(f"[导出] df_sep_{tag.lower()} 插值前原始数据 → debug_sep_{tag.lower()}_RAW.csv，行数={len(df)}")
        #
        # # 3. 阶段②：插值后（df_cw / df_ccw）
        # for tag, df in [("CW", df_cw), ("CCW", df_ccw)]:
        #     cols = [c for c in debug_cols if c in df.columns]
        #     df[cols].to_csv(f"./debug_cw_{tag.lower()}_INTERP.csv", index=False)
        #     print(f"[导出] df_{tag.lower()} 插值后数据 → debug_cw_{tag.lower()}_INTERP.csv，行数={len(df)}")

        #return df_idx_cw, df_idx_ccw, df_sep_cw, df_sep_ccw, df_cw, df_ccw
        # perofm the virtual calibration 
        df_cw_calib = calc_df_calibrated(df_cw, adc_dict, stiffness_dict)
        df_ccw_calib = calc_df_calibrated(df_ccw, adc_dict, stiffness_dict)
        
        ######################################  Calculate the zero angle offset ############################################################
        
        # def circular_error(a, ref, period):
        #     # 1. Vectorized modulo calculation
        #     unwrapped_err = (a / 2**16 * period - ref) % period
            
        #     # 2. Vectorized conditional logic
        #     half_period = period / 2
        #     err_adjusted = np.where(unwrapped_err >= half_period, 
        #                             unwrapped_err - period, 
        #                             unwrapped_err)
        #     # 3. Rescale back
        #     return err_adjusted * 2**16  / period
    
    
        def circular_error(a, ref, period):
            """
            Compute circular error and unwrap it around the circular mean.
        
            Parameters
            ----------
            a : array_like
                Sensor values in uint16 counts.
            ref : array_like or scalar
                Reference values in the same physical units as `period`.
            period : float
                Full-scale period (e.g. 360 for degrees).
        
            Returns
            -------
            error : ndarray
                Error unwrapped around the circular mean.
            """
        
            # Convert encoder counts to physical units
            sensor = a.astype(float) * period / 2**16
        
            # Wrapped error in [-period/2, period/2)
            error = ((sensor - ref + period / 2) % period) - period / 2
        
            # Convert to radians for circular statistics
            error_rad = error * (2 * np.pi / period)
        
            # Circular mean
            mean_sin = np.mean(np.sin(error_rad))
            mean_cos = np.mean(np.cos(error_rad))
            center_rad = np.arctan2(mean_sin, mean_cos)
        
            # Unwrap relative to circular mean
            unwrapped_error = (
                ((error_rad - center_rad + np.pi) % (2 * np.pi)) - np.pi
                + center_rad
            )
        
            # Convert back to original units
            error_unwrapped = unwrapped_error * period / (2 * np.pi)
        
            # Optional: return in encoder counts like your original function
            return error_unwrapped * 2**16 / period
        
        def circular_error_with_center(a, ref, period, center_rad_override=None):
            """
            Compute circular error with an optional center_rad override to fix seam splits.
            """
            # Convert encoder counts to physical units
            sensor = a.astype(float) * period / 2**16
            
            # Wrapped error in [-period/2, period/2)
            error = ((sensor - ref + period / 2) % period) - period / 2
            
            # Convert to radians for circular statistics
            error_rad = error * (2 * np.pi / period)
            
            if center_rad_override is not None:
                center_rad = center_rad_override
            else:
                # Circular mean
                mean_sin = np.mean(np.sin(error_rad))
                mean_cos = np.mean(np.cos(error_rad))
                center_rad = np.arctan2(mean_sin, mean_cos)
            
            # Unwrap relative to circular mean / center
            unwrapped_error = (
                ((error_rad - center_rad + np.pi) % (2 * np.pi)) - np.pi
                + center_rad
            )
            
            # Convert back to original units
            error_unwrapped = unwrapped_error * period / (2 * np.pi)
        
            # Return in 16-bit signed encoder counts
            return error_unwrapped * 2**16 / period
        
        
        def process_signal_pair(df_cw, df_ccw, col_name, out_col_name, ref_col, period):
            """
            Checks the combined CW and CCW error span. If span >= 2^15, 
            shifts center_rad by pi to eliminate the wrap-around split.
            """
            a_cw = df_cw[col_name]
            a_ccw = df_ccw[col_name]
            ref_cw = df_cw[ref_col]
            ref_ccw = df_ccw[ref_col]
            
            # 1. Run standard calculation first to find natural center_rad
            sensor_cw = a_cw.astype(float) * period / 2**16
            error_cw = ((sensor_cw - ref_cw + period / 2) % period) - period / 2
            error_rad_cw = error_cw * (2 * np.pi / period)
            
            sensor_ccw = a_ccw.astype(float) * period / 2**16
            error_ccw = ((sensor_ccw - ref_ccw + period / 2) % period) - period / 2
            error_rad_ccw = error_ccw * (2 * np.pi / period)
            
            combined_rad = np.concatenate([error_rad_cw, error_rad_ccw])
            mean_sin = np.mean(np.sin(combined_rad))
            mean_cos = np.mean(np.cos(combined_rad))
            base_center_rad = np.arctan2(mean_sin, mean_cos)
            
            # Initial error evaluation
            err_cw_init = circular_error_with_center(a_cw, ref_cw, period, base_center_rad)
            err_ccw_init = circular_error_with_center(a_ccw, ref_ccw, period, base_center_rad)
            
            # Check max - min span across both datasets
            combined_err = np.concatenate([err_cw_init, err_ccw_init])
            error_span = np.max(combined_err) - np.min(combined_err)
            
            # 2. If span >= 2^15, shift center_rad by pi to flip the cut seam and close the gap
            if error_span >= 2**15:
                adjusted_center_rad = base_center_rad + np.pi
                df_cw[out_col_name] = circular_error_with_center(a_cw, ref_cw, period, adjusted_center_rad)
                df_ccw[out_col_name] = circular_error_with_center(a_ccw, ref_ccw, period, adjusted_center_rad)
            else:
                df_cw[out_col_name] = err_cw_init
                df_ccw[out_col_name] = err_ccw_init
        
        
        # --- Execution ---
        process_signal_pair(df_cw_calib, df_ccw_calib, 'IC1_calc_A1', 'IC1_AGL_1_err_bfr', 'Ref_IS', 30)
        process_signal_pair(df_cw_calib, df_ccw_calib, 'IC2_calc_A1', 'IC2_AGL_1_err_bfr', 'Ref_IS', 30)
        process_signal_pair(df_cw_calib, df_ccw_calib, 'IC1_calc_A2', 'IC1_AGL_2_err_bfr', 'Ref_IS', 45)
        process_signal_pair(df_cw_calib, df_ccw_calib, 'IC2_calc_A2', 'IC2_AGL_2_err_bfr', 'Ref_IS', 45)
        
        df_ccw_calib_zero = df_ccw_calib[(df_ccw_calib['Ref_IS'] >= range_min) & (df_ccw_calib['Ref_IS'] <= range_max) ]
        df_cw_calib_zero = df_cw_calib[(df_cw_calib['Ref_IS'] >= range_min) & (df_cw_calib['Ref_IS'] <= range_max)]
        
        # Determines the required zero offset for Angle 1 and Angle 2 so that the torque hysteresis is symmetrical around 0
        ic1_A1_offset = calc_zero(pd.concat([df_cw_calib_zero['IC1_AGL_1_err_bfr'], df_ccw_calib_zero['IC1_AGL_1_err_bfr']], axis=1))
        ic1_A2_offset = calc_zero(pd.concat([df_cw_calib_zero['IC1_AGL_2_err_bfr'], df_ccw_calib_zero['IC1_AGL_2_err_bfr']], axis=1))
        ic2_A1_offset = calc_zero(pd.concat([df_cw_calib_zero['IC2_AGL_1_err_bfr'], df_ccw_calib_zero['IC2_AGL_1_err_bfr']], axis=1))
        ic2_A2_offset = calc_zero(pd.concat([df_cw_calib_zero['IC2_AGL_2_err_bfr'], df_ccw_calib_zero['IC2_AGL_2_err_bfr']], axis=1))
    
        adc_dict['IC1']['Angle_1_offset']  = np.uint16(ic1_A1_offset)
        adc_dict['IC1']['Angle_2_offset']  = np.uint16(ic1_A2_offset)
        adc_dict['IC2']['Angle_1_offset']  = np.uint16(ic2_A1_offset)
        adc_dict['IC2']['Angle_2_offset']  = np.uint16(ic2_A2_offset)
        
        # zero offset calibration
        # IC1 
        df_cw_calib_zero['IC1_AGL_1_off'] = ((df_cw_calib['IC1_calc_A1'].astype(np.int64) +   ic1_A1_offset) % 65536)
        
        df_ccw_calib_zero['IC1_AGL_1_off'] = ((df_ccw_calib['IC1_calc_A1'].astype(np.int64) + ic1_A1_offset) % 65536)
        
        df_cw_calib_zero['IC1_AGL_2_off'] = ((df_cw_calib['IC1_calc_A2'].astype(np.int64) +   ic1_A2_offset) % 65536)
        
        df_ccw_calib_zero['IC1_AGL_2_off'] = ((df_ccw_calib['IC1_calc_A2'].astype(np.int64) + ic1_A2_offset) % 65536)
        
        
        # IC2
        df_cw_calib_zero['IC2_AGL_1_off'] = ((df_cw_calib['IC2_calc_A1'].astype(np.int64) + ic2_A1_offset) % 65536)
        
        df_ccw_calib_zero['IC2_AGL_1_off'] = ((df_ccw_calib['IC2_calc_A1'].astype(np.int64) + ic2_A1_offset) % 65536)
    
        df_cw_calib_zero['IC2_AGL_2_off'] = ((df_cw_calib['IC2_calc_A2'].astype(np.int64) + ic2_A2_offset) % 65536)
          
        df_ccw_calib_zero['IC2_AGL_2_off'] = ((df_ccw_calib['IC2_calc_A2'].astype(np.int64) + ic2_A2_offset) % 65536)
        
        # zero point verification
        df_cw_calib_zero['IC1_AGL_1_err_aft'] = circular_error(df_cw_calib_zero['IC1_AGL_1_off'], df_cw_calib_zero['Ref_IS'], 30)
        df_ccw_calib_zero['IC1_AGL_1_err_aft'] = circular_error(df_ccw_calib_zero['IC1_AGL_1_off'], df_ccw_calib_zero['Ref_IS'], 30)
        
        df_cw_calib_zero['IC2_AGL_1_err_aft'] = circular_error(df_cw_calib_zero['IC2_AGL_1_off'], df_cw_calib_zero['Ref_IS'], 30)
        df_ccw_calib_zero['IC2_AGL_1_err_aft'] = circular_error(df_ccw_calib_zero['IC2_AGL_1_off'], df_ccw_calib_zero['Ref_IS'], 30)
        
        df_cw_calib_zero['IC1_AGL_2_err_aft'] = circular_error(df_cw_calib_zero['IC1_AGL_2_off'], df_cw_calib_zero['Ref_IS'], 45)
        df_ccw_calib_zero['IC1_AGL_2_err_aft'] = circular_error(df_ccw_calib_zero['IC1_AGL_2_off'], df_ccw_calib_zero['Ref_IS'], 45)
        
        df_cw_calib_zero['IC2_AGL_2_err_aft'] = circular_error(df_cw_calib_zero['IC2_AGL_2_off'], df_cw_calib_zero['Ref_IS'], 45)
        df_ccw_calib_zero['IC2_AGL_2_err_aft'] = circular_error(df_ccw_calib_zero['IC2_AGL_2_off'], df_ccw_calib_zero['Ref_IS'], 45)
    
        # CHECK THE INDUCTIVE ZERO - POINT QUALITY
        signals = [
            'IC1_AGL_1_err_aft',
            'IC2_AGL_1_err_aft',
            'IC1_AGL_2_err_aft',
            'IC2_AGL_2_err_aft'
        ]
        
        for sig in signals:
            cw_dev = np.max(np.abs(df_cw_calib_zero[sig]))
            ccw_dev = np.max(np.abs(df_ccw_calib_zero[sig]))
    
            quality = 100 * (1 - abs(cw_dev - ccw_dev) / max(cw_dev, ccw_dev))
            
            diff = abs(cw_dev - ccw_dev)
            # print(f"{sig}: ",
            #       f"CW={cw_dev:.1f}, "
            #       f"CCW={ccw_dev:.1f}, "
            #       f"Diff={diff:.1f}"
            #       )
            
            if quality < 70:
                print(f"WARNING: {sig.split('_err')[0]} CW / CCW asymmetry exceeds 30%. Verify the Zero-point calibration settings!")
        
        #### WRITES THE INDUCTIVE ANGLE OFFSETS #########################################################
        raw_json = write_custom_json(json_path, raw_json,'i1', [adc_dict['IC1']['Angle_1_offset'] ,adc_dict['IC1']['Angle_2_offset']])
        raw_json = write_custom_json(json_path, raw_json,'i2', [adc_dict['IC2']['Angle_1_offset'] ,adc_dict['IC2']['Angle_2_offset']])
        
        
        ######################################### SAS  ########################################################################################
        # if calibrate_hall_ic_zero == True:
        #
        #     df_cw_mag = df_cw_calib[df_cw_calib['M1'].notna() & (df_cw_calib['M1'] != 0)]
        #     df_ccw_mag = df_ccw_calib[df_ccw_calib['M1'].notna() & (df_ccw_calib['M1'] != 0)]
        #
        #     #df_cw_calib['M1'].fillna(0, inplace=True)
        #     #df_ccw_calib['M1'].fillna(0, inplace=True)
        #
        #     #df_cw_calib['M1_vector'] = df_cw['M1_vector_len']
        #     #df_ccw_calib['M1_vector'] = df_ccw['M1_vector_len']
        #
        #     # Zero - setting Magnetic IC
        #     def calc_m1_offset(df_cw_mag, df_ccw_mag):
        #         x_min = min(
        #             df_ccw_mag['Ref_IS'].min(),
        #             df_cw_mag['Ref_IS'].min()
        #         )
        #
        #         x_max = max(
        #             df_ccw_mag['Ref_IS'].max(),
        #             df_cw_mag['Ref_IS'].max()
        #         )
        #
        #         x_span = x_max - x_min
        #
        #         # Select valid range based on available X-axis size
        #         # the magnetic one is having a period of 189deg x 2 = 378 - use the complete range
        #         if 399 <= x_span < 800:
        #             range_min = 11
        #             range_max = 389
        #         elif x_span >= 800:
        #             range_min = 20
        #             range_max = 776
        #         else:
        #             raise ValueError(
        #                 f"Unsupported X-axis size: {x_span:.1f}. Expected >380."
        #             )
        #
        #         # Filter valid range
        #         df_ccw_mag = df_ccw_mag[
        #             (df_ccw_mag['Ref_IS'] >= range_min) &
        #             (df_ccw_mag['Ref_IS'] <= range_max)
        #         ]
        #
        #         df_cw_mag = df_cw_mag[
        #             (df_cw_mag['Ref_IS'] >= range_min) &
        #             (df_cw_mag['Ref_IS'] <= range_max)
        #         ]
        #
        #         combined = pd.concat([df_cw_mag, df_ccw_mag])
        #
        #         # 1. Convert the RAW error (in counts) to Radians
        #         sensor_deg = combined['M1'] / 65536 * 360
        #         ref_deg = combined['Ref_IS'] * 80 / 42
        #         error_rad = np.radians((-sensor_deg + ref_deg + 180) % 360 - 180)
        #
        #         # 2. Find the min and max error using vector components to safely handle wrap-around
        #         # (Converting back to degrees/counts for the bounds)
        #         error_deg = np.degrees(error_rad)
        #
        #         # Alternatively, find min/max via circular statistics (using sin/cos components)
        #         mean_sin = np.mean(np.sin(error_rad))
        #         mean_cos = np.mean(np.cos(error_rad))
        #         center_error_rad = np.arctan2(mean_sin, mean_cos)
        #
        #         # Unwrap errors safely
        #         unwrapped_error_deg = np.degrees(
        #             (error_rad - center_error_rad + np.pi) % (2 * np.pi) - np.pi
        #         ) + np.degrees(center_error_rad)
        #
        #         # Find the true bounds of the spread
        #         min_error_deg = np.min(unwrapped_error_deg)
        #         max_error_deg = np.max(unwrapped_error_deg)
        #
        #         # The center of the spread (Mid-range)
        #         midpoint_error_deg = -(min_error_deg + max_error_deg) / 2
        #
        #         #print (midpoint_error_deg)
        #         # Convert to counts
        #         midpoint_error_counts = (midpoint_error_deg)/360*65536
        #         return int(midpoint_error_counts)
        #
        #
        #     #df_cw_mag['M1_err_bfr'] = ((-df_cw_mag['M1']/65536*360*42/80 + df_cw_mag['Ref_IS']+ 189/2)%189 - 189/2)
        #     #df_ccw_mag['M1_err_bfr'] = ((-df_ccw_mag['M1']/65536*360*42/80  + df_ccw_mag['Ref_IS'] + 189/2)%189 - 189/2)
        #
        #     M1_offset = calc_m1_offset(df_cw_mag, df_ccw_mag)
        #
        #     adc_dict['M1_offset'] = np.uint16(M1_offset%65536)
        #
        #     df_cw_mag['M1_off'] = (df_cw_mag['M1'].astype(np.int64) - M1_offset) % 65536
        #
        #     df_ccw_mag['M1_off'] = (df_ccw_mag['M1'].astype(np.int64) - M1_offset) % 65536
        #
        #     df_cw_mag['M1_err_aft'] = ((-df_cw_mag['M1_off']/65536*360*42/80 + df_cw_mag['Ref_IS'] +189/2)%189 - 189/2)
        #     df_ccw_mag['M1_err_aft'] = ((-df_ccw_mag['M1_off']/65536*360*42/80 + df_ccw_mag['Ref_IS'] +189/2)%189 - 189/2)
        #
        #     # CHECK THE MAGNETIC ZERO - POINT QUALITY
        #     signals = ['M1_err_aft']
        #
        #     for sig in signals:
        #         cw_dev = np.max(np.abs(df_cw_mag[sig]))
        #         ccw_dev = np.max(np.abs(df_ccw_mag[sig]))
        #
        #         quality = 100 * (1 - abs(cw_dev - ccw_dev) / max(cw_dev, ccw_dev))
        #
        #         diff = abs(cw_dev - ccw_dev)
        #         # print(f"{sig}: ",
        #         #       f"CW={cw_dev:.1f}, "
        #         #       f"CCW={ccw_dev:.1f}, "
        #         #       f"Diff={diff:.1f}"
        #         #       )
        #
        #         if quality < 70:
        #             print(f"WARNING: {sig.split('_err')[0]} CW / CCW asymmetry exceeds 30%. Verify the Zero-point calibration settings!")
        #
        #     #### WRITES THE MAGNETIC ANGLE OFFSETS #########################################################
        #     raw_json = write_magnetic_zero_angle_json(json_path, raw_json, 'm1', adc_dict['M1_offset'])
        #
        # else:
        #     print ('\nNo Hall IC zero-point calibration!\n')
            
        if plot_results == True:
            import matplotlib.pyplot as plt
            
            # Create a 4-row by 2-column subplot layout
            fig, ax = plt.subplots(4, 2, sharey=False, sharex=True, figsize=(18, 18))
            
            # --- Row 0: IC1 Before Offset ---
            ax[0][0].set_title('IC1 Angle 1 Before Angle Offset')
            ax[0][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_1_err_bfr'], label='IC1_A1 CW')
            ax[0][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_1_err_bfr'], label='IC1_A1 CCW')
            
            ax[0][1].set_title('IC1 Angle 2 Before Angle Offset')
            ax[0][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_2_err_bfr'], label='IC1_A2 CW')
            ax[0][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_2_err_bfr'], label='IC1_A2 CCW')
            
            # --- Row 1: IC2 Before Offset ---
            ax[1][0].set_title('IC2 Angle 1 Before Angle Offset')
            ax[1][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_1_err_bfr'], label='IC2_A1 CW')
            ax[1][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_1_err_bfr'], label='IC2_A1 CCW')
            
            ax[1][1].set_title('IC2 Angle 2 Before Angle Offset')
            ax[1][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_2_err_bfr'], label='IC2_A2 CW')
            ax[1][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_2_err_bfr'], label='IC2_A2 CCW')
            
            # --- Row 2: After Correction - Angle 1 (IC1 & IC2 Combined) ---
            ax[2][1].set_title('After Zero Offset - Angle 1 (IC1 & IC2)')
            ax[2][1].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC1_AGL_1_err_aft'], label='IC1_A1 aft CW', color='g', linestyle='--')
            ax[2][1].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC1_AGL_1_err_aft'], label='IC1_A1 aft CCW', color='g')
            ax[2][1].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC2_AGL_1_err_aft'], label='IC2_A1 aft CW', color='b', linestyle='--')
            ax[2][1].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC2_AGL_1_err_aft'], label='IC2_A1 aft CCW', color='b')
            
            # --- Row 3: After Correction - Angle 2 (IC1 & IC2 Combined) ---
            ax[3][1].set_title('After Zero Offset - Angle 2 (IC1 & IC2)')
            ax[3][1].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC1_AGL_2_err_aft'], label='IC1_A2 aft CW', color='g', linestyle='--')
            ax[3][1].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC1_AGL_2_err_aft'], label='IC1_A2 aft CCW', color='g')
            ax[3][1].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC2_AGL_2_err_aft'], label='IC2_A2 aft CW', color='b', linestyle='--')
            ax[3][1].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC2_AGL_2_err_aft'], label='IC2_A2 aft CCW', color='b')
            
            # --- Global Legend Gathering Loop ---
            handles, labels = [], []
            for row in ax:
                for single_ax in row:
                    handles, labels = single_ax.get_legend_handles_labels()
                    if labels:  # Only add a legend if there are lines with labels in this subplot
                        single_ax.legend(loc='best', fontsize='small')
            
            #fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.99), ncol=4)
            
            # if calibrate_hall_ic_zero == True:
            #     ax[2][0].set_title('Hall IC ERROR before Zero-Angle offset Main Gear Ref')
            #     ax[2][0].plot(df_cw_mag['Ref_IS'],  df_cw_mag['M1'], linestyle='--')
            #     ax[2][0].plot(df_ccw_mag['Ref_IS'],  df_ccw_mag['M1'])
            
            # Loop through every subplot in your grid and turn on the grid
            for row in ax:
                for single_ax in row:
                    single_ax.grid(True, alpha=0.3)
                    
            fig.tight_layout() 
            
            fig2, ax2 = plt.subplots(3, 2, sharey=False, sharex=True,  figsize=(18,15))
            ax2[0][0].set_title('IC1_Angl_1_after Zero-Angle offset')
            ax2[0][0].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC1_AGL_1_off'])
            ax2[0][0].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC1_AGL_1_off'], linestyle='--')
            ax2[0][0].axvline(30, color='black', linestyle='--')
            ax2[0][0].axvline(60, color='black', linestyle='--')
            ax2[0][0].axvline(90, color='black', linestyle='--')
            ax2[0][0].axvline(120, color='black', linestyle='--')
            
            ax2[0][1].set_title('IC1_Angl_2_after Zero-Angle offset')
            ax2[0][1].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC1_AGL_2_off'])
            ax2[0][1].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC1_AGL_2_off'], linestyle='--')
            ax2[0][1].axvline(45, color='black', linestyle='--')
            ax2[0][1].axvline(90, color='black', linestyle='--')
            ax2[0][1].axvline(135, color='black', linestyle='--')
            ax2[0][1].axvline(180, color='black', linestyle='--')
            
            ax2[1][0].set_title('IC2_Angl_1_after Zero-Angle offset')
            ax2[1][0].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC2_AGL_1_off'])
            ax2[1][0].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC2_AGL_1_off'], linestyle='--')
            ax2[1][0].axvline(30, color='black', linestyle='--')
            ax2[1][0].axvline(60, color='black', linestyle='--')
            ax2[1][0].axvline(90, color='black', linestyle='--')
            ax2[1][0].axvline(120, color='black', linestyle='--')
            
            ax2[1][1].set_title('IC2_Angl_2_after Zero-Angle offset')
            ax2[1][1].plot(df_cw_calib_zero['Ref_IS'], df_cw_calib_zero['IC2_AGL_2_off'])
            ax2[1][1].plot(df_ccw_calib_zero['Ref_IS'], df_ccw_calib_zero['IC2_AGL_2_off'], linestyle='--')
            ax2[1][1].axvline(45, color='black', linestyle='--')
            ax2[1][1].axvline(90, color='black', linestyle='--')
            ax2[1][1].axvline(135, color='black', linestyle='--')
            ax2[1][1].axvline(180, color='black', linestyle='--')
            
            # if calibrate_hall_ic_zero == True:
            #     ax2[2][1].set_title('Hall IC ERROR after Zero-Angle offset Main Gear Ref')
            #     ax2[2][1].plot(df_cw_mag['Ref_IS'], df_cw_mag['M1_off'], linestyle='--')
            #     ax2[2][1].plot(df_ccw_mag['Ref_IS'], df_ccw_mag['M1_off'])
            #     ax2[2][1].axvline(0, color='red', linestyle='--')
            #     ax2[2][1].axvline(189, color='red', linestyle='--')
            #     ax2[2][1].axvline(189 * 2, color='red', linestyle='--')
                
            for row in ax2:
                for single_ax in row:
                    single_ax.grid(True, alpha=0.3)
                    
            fig2.tight_layout()
            
        print("FINISH STEP 2")    
        return raw_json

    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {e}")
        traceback.print_exc()
    
