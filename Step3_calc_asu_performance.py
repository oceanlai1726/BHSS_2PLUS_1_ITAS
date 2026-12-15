# -*- coding: utf-8 -*-
"""
Created on Monday December 15 16:16:09 2025
@author: Iliya Serkyov Bourns Electronics GmbH
"""
import numpy as np
from scipy.fft import fft, fftfreq
import ujson
import pandas as pd
import warnings
import traceback
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")

script_path = Path(__file__)

__S3_version__  = "1.0.1"
__S3_latest_update__= datetime.fromtimestamp(script_path.stat().st_mtime).strftime('%b %d, %Y at %H:%M')


def find_min_max (signal):
    
    if abs(min(signal))> abs(max(signal)):
        return np.min(signal)
    else:
        return np.max(signal)


def load_and_format_json(json_path=None, raw_json=None, direction=None):
    """
    Fast + consistent orjson version:
    - Uses orjson for ALL JSON parsing
    - Accepts file path OR already-loaded dict
    - Handles string-encoded JSON inside the structure
    """
    
    # LOAD JSON (orjson)
    raw = raw_json

    # EXTRACT DATA
    rsu = raw["log"]["daq"]["rsu"]
    data_raw = rsu[direction]
    headers = rsu["header"]

    # HANDLE STRING-ENCODED JSON (use orjson)
    if isinstance(data_raw, str):
        # orjson expects bytes (fast path)
        data = ujson.loads(data_raw)
    else:
        data = data_raw

    # FAST DataFrame creation
    arr = np.asarray(data)
    df = pd.DataFrame(arr, columns=headers[:len(data[0])])

    # Normalize signal ONLY if it exists
    if "signal" in df.columns:
        df["signal"] = df["signal"].astype(str)

    return df


def interpolate_wrap_16bit(series):
    # 1. Work with float to handle NaNs and avoid overflow
    s = series.astype(float)
    
    # 2. Extract only valid (non-NaN) data for unwrapping
    valid_mask = s.notna()
    valid_values = s[valid_mask].values
    
    if len(valid_values) < 2:
        return s.interpolate() # Fallback for empty/single data

    # 3. Unwrap the valid values. 
    # period = 2**16 (65536). np.unwrap expects radians by default, 
    # so we explicitly set the period.
    unwrapped_valid = np.unwrap(valid_values, period=2**16)
    
    # 4. Map these back into the series
    s_unwrapped = s.copy()
    s_unwrapped.loc[valid_mask] = unwrapped_valid
    
    # 5. Interpolate in the linear (unwrapped) space
    s_interp = s_unwrapped.interpolate(method='linear')
    
    # 6. Wrap back to [0, 65535]
    return s_interp % 65536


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


def interpolate_df_data(df, torque_stiffness):
    
    #df2 = df.copy()
    # --------------------------------------------------
    # 1. Interpolate ADC channels (polynomial)
    # --------------------------------------------------
    adc_cols = [
        'IC1_adc1_x', 'IC1_adc1_y', 'IC1_adc2_x', 'IC1_adc2_y',
        'IC2_adc1_x', 'IC2_adc1_y', 'IC2_adc2_x', 'IC2_adc2_y'
    ]
    
    df[adc_cols] = (
        df[adc_cols]
        .interpolate(method='polynomial', order=3)
        .ffill()
        .bfill()
    )

    # --------------------------------------------------
    # 2. Interpolate magnetic channels
    # --------------------------------------------------
    if 'M1' in df.columns:
        df['M1'] = interpolate_wrap_16bit(df['M1'])
    
    if 'M1_vector_len' in df.columns:
        df['M1_vector_len'] = (
            df['M1_vector_len']
            .interpolate(method='linear')
            .ffill()
            .bfill()
        )

    # --------------------------------------------------
    # 2. Interpolate magnetic channels
    # --------------------------------------------------
    if 'M1' in df.columns:
        df['M1'] = interpolate_wrap_16bit(df['M1'])
    
    if 'M1_vector_len' in df.columns:
        df['M1_vector_len'] = (
            df['M1_vector_len']
            .interpolate(method='linear')
            .ffill()
            .bfill()
        )

    # --------------------------------------------------
    # 3. Process ICs
    # --------------------------------------------------
    df = calc_A1_A2(df, torque_stiffness)

    return df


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
            M1_tmp = np.where(df['itr_cnt'].isin([0,2,4]), df['mag_1'], np.nan),
            M1v_tmp = np.where(df['itr_cnt'].isin([1,3]), df['mag_1'], np.nan),
        )
        .groupby('time', as_index=True)
        .agg(
            Ref_IS=('ref_angle_is', 'first'),
            Ref_OS=('ref_angle_os', 'first'),
            M1=('M1_tmp', 'first'),
            M1_vector_len=('M1v_tmp', 'first')
        )
    )

    # --------------------------------------------------
    # 5. Final result
    # --------------------------------------------------
    result = meta.join(pivoted).reset_index()
    return result


def perform_FFT(x, y):
    x, y = np.asarray(x), np.asarray(y)
    N = len(y)
    fs = 1.0 / np.mean(np.diff(x))
    T = 1.0 / fs
    yf = fft(y)
    xf = fftfreq(N, T)[:N // 2]
    x_360 = np.array([360 / f if f != 0 else 0 for f in xf])
    return x_360, yf, xf


def trq_error (trq_signal, trq_range):
    
    return ((trq_signal/65536*trq_range + trq_range/2) % trq_range - trq_range/2)


def torque_error_asu(trq_err, trq_range):

    ptp_error = np.ptp(trq_err)
    trq_abs_err = find_min_max (trq_err)
    return  round(ptp_error,3), round(trq_abs_err,3)


def calc_lfr(x, y, range_deg):
    """Low-frequency ripple adjusted for total angle span"""
    _, yf, _ = perform_FFT(x, y)
    n_harmonics = int(max(5, range_deg / 360 * 5))  # scale with turns
    filtered = np.zeros_like(yf, dtype=complex)
    filtered[1:n_harmonics+1] = yf[1:n_harmonics+1]
    filtered[-n_harmonics:] = yf[-n_harmonics:]
    filtered[0] = 0
    lfr = np.ptp(np.fft.ifft(filtered).real)
    
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(1, sharey=False, sharex=True,  figsize=(18,15))
    # ax.plot(x, y)
    # ax.plot(x, np.fft.ifft(filtered).real)
    
    return lfr


def calc_hfr(x, y, range_deg):
    """High-frequency ripple adjusted for total angle span"""
    _, yf, _ = perform_FFT(x, y)
    start = int(max(6, range_deg / 360 * 6))
    stop = int(max(120, range_deg / 360 * 120))
    filtered = np.zeros_like(yf, dtype=complex)
    filtered[start:stop] = yf[start:stop]
    filtered[-stop:-start] = yf[-stop:-start]
    filtered[0] = 0
    hfr = np.ptp(np.fft.ifft(filtered).real)
    
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(2, sharey=False, sharex=True,  figsize=(18,15))
    # #ax[0].plot(x, y)
    # ax[0].plot(x, np.fft.ifft(filtered).real)
    
    return hfr


def noise_ripple(x, y, range_deg):
    """Noise ripple calculation adjusted for rotation range"""
    _, yf, _ = perform_FFT(x, y)

    band = 120      # fixed cutoff

    filtered = yf.copy()
    filtered[band:-band] = 0
    filtered[0] = 0
    
    recon = np.fft.ifft(filtered).real
    residual = y - recon
    bhss_offset = max(recon) if abs(max(recon)) > abs(min(recon)) else min(recon)
    
    # import matplotlib.pyplot as plt
    # fig, ax = plt.subplots(2, sharey=False, sharex=True,  figsize=(18,15))
    # #ax[1].plot(x, y)
    # ax[1].plot(x, residual)
    
    return np.ptp(residual[2:-2]), bhss_offset


# def read_stiffness_from_json(json_path, raw_json):
#     """
#     Reads the JSON config and extracts torque stiffness for both ICs.
#     """
#     try:
#
#         if not raw_json:
#             print ('Raw json not available! Loading json!')
#             with open(json_path, "rb") as f:
#                 raw_json = ujson.loads(f.read())
#         else:
#             raw = raw_json
#
#         # Accessing the setup path: config -> setup -> default_memory
#         memory = raw['config']['setup']['default_memory']
#
#         # Based on the image, the register name is at index [1]
#         # and the value is at index [2] of the 17th array element.
#         ic1_val = memory['ind1_regs'][17][2]
#         ic2_val = memory['ind2_regs'][17][2]
#
#         return {
#             "IC1_stiffness": int(ic1_val),
#             "IC2_stiffness": int(ic2_val)
#         }, raw
#
#     except (KeyError, IndexError, ValueError) as e:
#         print(f"Error: Structure of JSON does not match expectations. {e}")
#
#     return None, {}
def read_stiffness_from_json(json_path, raw_json):
    """
    Reads the JSON config and extracts torque stiffness for both ICs.
    """
    try:

        if not (isinstance(raw_json, dict) and "config" in raw_json):
            print ('Raw json not available! Loading json!')
            with open(json_path, "rb") as f:
                raw_json = ujson.loads(f.read())
                raw = raw_json
        else:
            raw = raw_json

        # Accessing the setup path: config -> setup -> default_memory
        memory = raw['config']['setup']['default_memory']

        # Based on the image, the register name is at index [1]
        # and the value is at index [2] of the 17th array element.
        ic1_val = memory['ind1_regs'][17][2]
        ic2_val = memory['ind2_regs'][17][2]

        stiffness = {
            "IC1_stiffness": int(ic1_val),
            "IC2_stiffness": int(ic2_val)
        }
        return stiffness, raw

    except (KeyError, IndexError, ValueError) as e:
        print(f"Error: Structure of JSON does not match expectations. {e}")

    # 异常兜底，保证永远返回 (dict , dict)，不要返回 None,{}
    return {"IC1_stiffness": None, "IC2_stiffness": None}, {}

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


def compute_hysteresis_and_linearity(df_cw_calib: pd.DataFrame, df_ccw_calib: pd.DataFrame,
    col_sas: str = 'SAS', col_ref: str = 'Ref_IS', fit_range_deg: float = 360):
    """
    Computes hysteresis and linearity max errors for CW and CCW.

    Assumptions:
    - Input dataframes are already filtered to the desired evaluation range
      (first cut to last cut).
    - Linearity is evaluated over the full remaining range.
    """

    movavg_window = 17

    # ------------------------------------------------------------------
    # Helper: subset within ±fit_range for hysteresis fit only
    # ------------------------------------------------------------------
    def subset_range(df, limit):
        return df[np.abs(df[col_ref]) <= limit].copy()

    # ------------------------------------------------------------------
    # Hysteresis
    # ------------------------------------------------------------------
    df_cw_fit = subset_range(df_cw_calib, fit_range_deg)
    df_ccw_fit = subset_range(df_ccw_calib, fit_range_deg)

    if df_cw_fit.empty or df_ccw_fit.empty:
        raise ValueError("Insufficient data for hysteresis calculation")

    def fit_line(df):
        alpha = df[col_ref].values
        y = df[col_sas].values
        b, a = np.polyfit(alpha, y, 1)
        return a, b

    a_cw, b_cw = fit_line(df_cw_fit)
    a_ccw, b_ccw = fit_line(df_ccw_fit)

    alpha_grid = np.linspace(-fit_range_deg, fit_range_deg, 1001)
    cw_fit = a_cw + b_cw * alpha_grid
    ccw_fit = a_ccw + b_ccw * alpha_grid

    hysteresis_deg = float(np.max(np.abs(cw_fit - ccw_fit)))

    # ------------------------------------------------------------------
    # Linearity error (full cut range)
    # ------------------------------------------------------------------
    def process_direction(df):

        if df.empty:
            raise ValueError("No data available for linearity evaluation")

        df = df.sort_values(col_ref).copy()

        # residual relative to ideal y = x
        df['residual'] = df[col_sas] - df[col_ref]

        # smooth residual
        df['residual_filt'] = df['residual'].rolling(
            window=movavg_window,
            center=True,
            min_periods=1
        ).mean()

        # reference to first cut value
        ref_idx = df.index[0]
        ref_val = df.loc[ref_idx, 'residual_filt']

        df['residual_corr'] = df['residual_filt'] - ref_val

        return float(np.max(np.abs(df['residual_corr'].values)))

    linearity_cw = process_direction(df_cw_calib)
    linearity_ccw = process_direction(df_ccw_calib)

    return hysteresis_deg, linearity_cw, linearity_ccw


def combine_param_dicts(cw_dict=None, ccw_dict=None, single_dict=None,defined_order=None):
    """
    Combine CW, CCW and direction-independent dictionaries into one DataFrame.

    Parameters
    ----------
    cw_dict : dict or None
        Dictionary with CW values
    ccw_dict : dict or None
        Dictionary with CCW values
    single_dict : dict or None
        Dictionary with direction-independent values

    Returns
    -------
    pandas.DataFrame
        Columns: ['parameter', 'cw', 'ccw', 'single']
    """

    cw_dict = cw_dict or {}
    ccw_dict = ccw_dict or {}
    single_dict = single_dict or {}
    defined_order = defined_order or []

    # Union of all parameter names
    all_keys = set(cw_dict) | set(ccw_dict) | set(single_dict)

    sorted_keys = []
    if defined_order:
        sorted_keys = [k for k in defined_order if k in all_keys]
        remaining_keys = sorted(list(all_keys - set(defined_order)))
        sorted_keys = sorted_keys + remaining_keys
    else:
        sorted_keys = sorted(list(all_keys))

    rows = []
    for key in sorted_keys:
        rows.append({
            "parameter": key,
            "cw": cw_dict.get(key),
            "ccw": ccw_dict.get(key),
            "single": single_dict.get(key)
        })

    return pd.DataFrame(rows)


def add_max_error_column(df, cols=('cw', 'ccw', 'single'), out_col='max_error'):
    """
    Adds a column with the max error (by absolute value) across given columns,
    keeping the original sign.
    """

    def max_signed(row):
        values = row[list(cols)].dropna()
        if values.empty:
            return np.nan
        return values.loc[values.abs().idxmax()]

    df[out_col] = df.apply(max_signed, axis=1)
    return df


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


def write_asu_param_max_from_df(json_path, raw_json, df, value_col='max_error'):
    """
    Writes only the max error value per parameter from a DataFrame into JSON
    at raw_json['log']['param'] and saves the file using ujson.

    Args:
        json_path (str): Path to the output JSON file to overwrite/save.
        raw_json (dict): JSON data already loaded in memory.
        df (DataFrame): Pandas DataFrame containing the data.
        value_col (str): The column name to extract values from.
    """
    # 1. Ensure the 'log' key exists, then ensure 'param' exists inside 'log'
    log_section = raw_json.setdefault('log', {})
    param_section = log_section.setdefault('param', {})

    # Write max values only (using zip for a clean speed boost over iterrows)
    for param, value in zip(df['parameter'], df[value_col]):
        
        # Handle NaN values safely before rounding
        if pd.isna(value):
            continue

        # Round to 3 decimal places and save to memory dict
        param_section[param] = round(float(value), 3)

    # Clean NumPy structures, serialize compactly via ujson, append newline, and write in 'wb' mode
    cleaned_data = _clean_numpy(raw_json)
    payload = (ujson.dumps(cleaned_data) + "\n").encode("utf-8")

    with open(json_path, 'wb') as f:
        f.write(payload)

    return raw_json


def calculate_asu_performance(json_path, raw_json, adc_dict, plot_results):
    
    print("\nSTART STEP 3")
    
    try:
        # readout the programmed stiffness parameter
        stiffness_dict, raw_json = read_stiffness_from_json(json_path, raw_json)
        
        ic1_torque_range = 15/map_stiffness_to_float(stiffness_dict['IC1_stiffness']) # determines the torque range of IC1
        ic2_torque_range = ic1_torque_range #15/map_stiffness_to_float(stiffness_dict['IC2_stiffness']) # determines the torque range of IC2
    
        # cutting the measured data to 360 deg if needed
        range_min = 20
        range_max = 380
        
        # read the ASU json measurement data
        df_idx_cw = load_and_format_json(json_path, raw_json, 'cw')
        df_idx_ccw = load_and_format_json(json_path, raw_json, 'ccw')
        
        # decompose the RSU json measurement data
        df_sep_cw = process_df_indices(df_idx_cw)
        df_sep_ccw = process_df_indices(df_idx_ccw)
        
        df_t_cw = df_sep_cw.dropna(subset=['IC1_T'])
        df_t_ccw = df_sep_ccw.dropna(subset=['IC1_T'])
        
        df_t_cw = df_t_cw[(df_t_cw['Ref_IS'] >= range_min) & (df_t_cw['Ref_IS'] <= range_max)]
        df_t_ccw = df_t_ccw[(df_t_ccw['Ref_IS'] <= range_max) & (df_t_ccw['Ref_IS'] >= range_min)]
        
        evaluation_range = range_max - range_min
        
        df_t_cw['IC1_T'] = trq_error(df_t_cw['IC1_T'], ic1_torque_range)
        df_t_cw['IC2_T'] = trq_error(df_t_cw['IC2_T'], ic2_torque_range)
        
        df_t_ccw['IC1_T'] = trq_error(df_t_ccw['IC1_T'], ic1_torque_range)
        df_t_ccw['IC2_T'] = trq_error(df_t_ccw['IC2_T'], ic2_torque_range)
        
        df_t_ccw['Tavg'] = (df_t_ccw['IC1_T'] + df_t_ccw['IC2_T'])/2 
        df_t_cw['Tavg']  = (df_t_cw['IC1_T']  + df_t_cw['IC2_T'])/2
        
        ######################################## TORQUE CHECKS #####################################################################################
        asu_trq_ccw = {}
        asu_trq_cw = {}
        
        # # Torque absolute and ptp error
        # asu_trq_ccw['asu_tq_ix_errptp_avg'], asu_trq_ccw['asu_tq_ix_errmax_avg'] = torque_error_asu(df_t_ccw['Tavg'], ic1_torque_range)
        # asu_trq_cw['asu_tq_ix_errptp_avg'], asu_trq_cw['asu_tq_ix_errmax_avg']  = torque_error_asu(df_t_cw['Tavg'], ic1_torque_range)
        #
        # asu_trq_ccw['asu_tq_i1_errptp'], asu_trq_ccw['asu_tq_i1_errmax'] = torque_error_asu(df_t_ccw['IC1_T'], ic1_torque_range)
        # asu_trq_cw['asu_tq_i1_errptp'], asu_trq_cw['asu_tq_i1_errmax']  = torque_error_asu(df_t_cw['IC1_T'], ic1_torque_range)
        #
        # asu_trq_ccw['asu_tq_i2_errptp'], asu_trq_ccw['asu_tq_i2_errmax'] = torque_error_asu(df_t_ccw['IC2_T'], ic2_torque_range)
        # asu_trq_cw['asu_tq_i2_errptp'], asu_trq_cw['asu_tq_i2_errmax']  = torque_error_asu(df_t_cw['IC2_T'], ic2_torque_range)
        
        # LFR 
        asu_trq_ccw['asu_tq_ix_lfr_avg'] = round(calc_lfr(df_t_ccw['Ref_IS'], df_t_ccw['Tavg'], evaluation_range), 3)
        asu_trq_cw['asu_tq_ix_lfr_avg']  = round(calc_lfr(df_t_cw['Ref_IS'], df_t_cw['Tavg'], evaluation_range), 3)
        
        asu_trq_ccw['asu_tq_i1_lfr']      = round(calc_lfr(df_t_ccw['Ref_IS'], df_t_ccw['IC1_T'], evaluation_range), 3)
        asu_trq_cw['asu_tq_i1_lfr']       = round(calc_lfr(df_t_cw['Ref_IS'], df_t_cw['IC1_T'], evaluation_range), 3)
        
        asu_trq_ccw['asu_tq_i2_lfr']      = round(calc_lfr(df_t_ccw['Ref_IS'], df_t_ccw['IC2_T'], evaluation_range), 3)
        asu_trq_cw['asu_tq_i2_lfr']       = round(calc_lfr(df_t_cw['Ref_IS'], df_t_cw['IC2_T'], evaluation_range), 3)
        
        # HFR 
        asu_trq_ccw['asu_tq_ix_hfr_avg'] = round(calc_hfr(df_t_ccw['Ref_IS'], df_t_ccw['Tavg'], evaluation_range), 3)
        asu_trq_cw['asu_tq_ix_hfr_avg']  = round(calc_hfr(df_t_cw['Ref_IS'], df_t_cw['Tavg'], evaluation_range), 3)
        
        asu_trq_ccw['asu_tq_i1_hfr']      = round(calc_hfr(df_t_ccw['Ref_IS'], df_t_ccw['IC1_T'], evaluation_range), 3)
        asu_trq_cw['asu_tq_i1_hfr']       = round(calc_hfr(df_t_cw['Ref_IS'], df_t_cw['IC1_T'], evaluation_range), 3)
        
        asu_trq_ccw['asu_tq_i2_hfr']      = round(calc_hfr(df_t_ccw['Ref_IS'], df_t_ccw['IC2_T'], evaluation_range), 3)
        asu_trq_cw['asu_tq_i2_hfr']       = round(calc_hfr(df_t_cw['Ref_IS'], df_t_cw['IC2_T'], evaluation_range), 3)
        
        # VHF or Noise ripple
        asu_trq_ccw['asu_tq_ix_vhf_avg'] = round(noise_ripple(df_t_ccw['Ref_IS'], df_t_ccw['Tavg'], evaluation_range)[0], 3)
        asu_trq_cw['asu_tq_ix_vhf_avg']  = round(noise_ripple(df_t_cw['Ref_IS'], df_t_cw['Tavg'], evaluation_range)[0], 3)
        
        asu_trq_ccw['asu_tq_i1_vhf']      = round(noise_ripple(df_t_ccw['Ref_IS'], df_t_ccw['IC1_T'], evaluation_range)[0], 3)
        asu_trq_cw['asu_tq_i1_vhf']       = round(noise_ripple(df_t_cw['Ref_IS'], df_t_cw['IC1_T'], evaluation_range)[0], 3)
        
        asu_trq_ccw['asu_tq_i2_vhf']      = round(noise_ripple(df_t_ccw['Ref_IS'], df_t_ccw['IC2_T'], evaluation_range)[0], 3)
        asu_trq_cw['asu_tq_i2_vhf']       = round(noise_ripple(df_t_cw['Ref_IS'], df_t_cw['IC2_T'], evaluation_range)[0], 3)
        
        # MSE
        asu_trq_ccw['asu_tq_ix_mse_avg'] = round(np.mean(df_t_ccw['Tavg']),3)
        asu_trq_cw['asu_tq_ix_mse_avg']  = round(np.mean(df_t_cw['Tavg']),3)
        
        asu_trq_ccw['asu_tq_i1_mse']      = round(np.mean(df_t_ccw['IC1_T']),3)
        asu_trq_cw['asu_tq_i1_mse']       = round(np.mean(df_t_cw['IC1_T']),3)
        
        asu_trq_ccw['asu_tq_i2_mse']      = round(np.mean(df_t_ccw['IC2_T']),3)
        asu_trq_cw['asu_tq_i2_mse']       = round(np.mean(df_t_cw['IC2_T']),3)
        
        # Channel to Channel error 
        # asu_trq_ccw['asu_tq_ix_c2cmax']   = abs(round(find_min_max(df_t_ccw['IC1_T'] - df_t_ccw['IC2_T']), 3))
        # asu_trq_cw['asu_tq_ix_c2cmax']    = abs(round(find_min_max(df_t_cw['IC1_T']  - df_t_cw['IC2_T']), 3))
        
        ######################################## Calculates the Steering angle related values ##################################################################
        range_min = 30
        range_max = 930
        
        
        # interpolate the ASU json measurement data
        df_cw = interpolate_df_data(df_sep_cw, stiffness_dict)
        df_ccw = interpolate_df_data(df_sep_ccw, stiffness_dict)
        
        df_cw_calib = calc_df_calibrated(df_cw, adc_dict, stiffness_dict)
        df_ccw_calib = calc_df_calibrated(df_ccw, adc_dict, stiffness_dict)
        
        ic1_A1_offset = adc_dict['IC1']['Angle_1_offset']
        ic1_A2_offset = adc_dict['IC1']['Angle_2_offset']
        ic2_A1_offset = adc_dict['IC2']['Angle_1_offset']  
        ic2_A2_offset = adc_dict['IC2']['Angle_2_offset']
        
        # zero offset calibration
        # print(f"  计算得到 df_cw_calib 前100行:\n{df_cw_calib.head(100)}")
        # print(f"  计算得到 df_cw_calib 后100行:\n{df_cw_calib.tail(100)}")
        # IC1 
        df_cw_calib['IC1_AGL_1_off'] = ((df_cw_calib['IC1_calc_A1'] + ic1_A1_offset  ) % 65536)
        
        df_ccw_calib['IC1_AGL_1_off'] = ((df_ccw_calib['IC1_calc_A1'] + ic1_A1_offset ) % 65536)
        
        df_cw_calib['IC1_AGL_2_off'] = ((df_cw_calib['IC1_calc_A2'] + ic1_A2_offset ) % 65536)
        
        df_ccw_calib['IC1_AGL_2_off'] = ((df_ccw_calib['IC1_calc_A2'] + ic1_A2_offset ) % 65536)
        
        # IC2
        df_cw_calib['IC2_AGL_1_off'] = ((df_cw_calib['IC2_calc_A1'] + ic2_A1_offset ) % 65536)
        
        df_ccw_calib['IC2_AGL_1_off'] = ((df_ccw_calib['IC2_calc_A1'] + ic2_A1_offset) % 65536)
    
        df_cw_calib['IC2_AGL_2_off'] = ((df_cw_calib['IC2_calc_A2'] + ic2_A2_offset ) % 65536)
          
        df_ccw_calib['IC2_AGL_2_off'] = ((df_ccw_calib['IC2_calc_A2'] + ic2_A2_offset ) % 65536)
        
        
        ############################################### SAS after zero correction  ###################################################################
        
        df_cw_calib['VA'] = 30*(round((2*(df_cw_calib['IC1_AGL_1_off'].astype(int) & 0xFFFF)/65536 -   \
                                       3*(df_cw_calib['IC2_AGL_2_off'].astype(int) & 0xFFFF)/65536),0)%3) + ((df_cw_calib['IC1_AGL_1_off'].astype(int) & 0xFFFF)/65536*360)/12
        
        df_ccw_calib['VA'] = 30*(round((2*(df_ccw_calib['IC1_AGL_1_off'].astype(int) & 0xFFFF)/65536 -   \
                                       3*(df_ccw_calib['IC2_AGL_2_off'].astype(int) & 0xFFFF)/65536),0)%3) + ((df_ccw_calib['IC1_AGL_1_off'].astype(int) & 0xFFFF)/65536*360)/12
        
        
        df_cw_calib['SAS']  = (90*(19*(round((21*(df_cw_calib['M1']/65536*360) - 40*df_cw_calib['VA'])/360,0))%21) +  \
                                            df_cw_calib['VA'] +945)%1890 - 945
        
        df_ccw_calib['SAS']  = (90*(19*(round((21*(df_ccw_calib['M1']/65536*360) - 40*df_ccw_calib['VA'])/360,0))%21) +  \
                                            df_ccw_calib['VA'] +944 )%1890 - 944
            
        df_cw_calib['SAS_err'] = df_cw_calib['SAS'] - df_cw_calib['Ref_IS']
        df_ccw_calib['SAS_err'] = df_ccw_calib['SAS'] - df_ccw_calib['Ref_IS'] 
        
        df_cw_calib['SAS_K_factor']  = (((21*df_cw_calib['M1'] /65536*360 - 40*df_cw_calib['VA']) /360) + 0.5)%1 - 0.5
        df_ccw_calib['SAS_K_factor'] = (((21*df_ccw_calib['M1']/65536*360 - 40*df_ccw_calib['VA'])/360) + 0.5)%1 - 0.5
        
        # # ######################################## STEERING ANGLE PARAMETERS #####################################################################################
        asu_sas_ccw = {}
        asu_sas_cw = {}
        asu_sas = {}
        
        df_cw_calib = df_cw_calib[(df_cw_calib['Ref_IS'] >= range_min) & (df_cw_calib['Ref_IS'] <= range_max)]
        df_ccw_calib = df_ccw_calib[(df_ccw_calib['Ref_IS'] <= range_max) & (df_ccw_calib['Ref_IS'] >= range_min)]
        
        
        # Magnet vector length  - not existing if the HALL IC is delivering SENT Signal 
        #asu_sas['asu_sa_m1_vectl_min']   = min(min(df_cw_calib['M1_vector_len']), min(df_cw_calib['M1_vector_len']))
        #asu_sas['asu_sa_m1_vectl_max']   = max(max(df_cw_calib['M1_vector_len']), max(df_cw_calib['M1_vector_len']))
        
        # Steering Angle abs error
        asu_sas_ccw['asu_sa_xx_errmax']   = abs(round(find_min_max (df_ccw_calib['SAS'] - df_ccw_calib['Ref_IS']),3))
        asu_sas_cw['asu_sa_xx_errmax']    = abs(round(find_min_max (df_cw_calib['SAS'] - df_cw_calib['Ref_IS']),3))
        
        # Steering Angle ptp error
        # asu_sas_ccw['asu_sa_xx_errptp']   = abs(round(np.ptp(df_ccw_calib['SAS'] - df_ccw_calib['Ref_IS']),3))
        # asu_sas_cw['asu_sa_xx_errptp']    = abs(round(np.ptp(df_cw_calib['SAS'] - df_cw_calib['Ref_IS']),3))
        #
        # Steering Angle hysteresis
        asu_sas['asu_sa_xx_hyst'] = round(compute_hysteresis_and_linearity(df_cw_calib, df_ccw_calib,  col_sas= 'SAS', col_ref='Ref_IS', fit_range_deg=360)[0] ,3)
        
        # Steering Angle non-linearity error
        asu_sas_cw['asu_sa_xx_lin'] = abs(round(compute_hysteresis_and_linearity(df_cw_calib, df_ccw_calib,  col_sas= 'SAS', col_ref='Ref_IS', fit_range_deg=360)[1] ,3))
        asu_sas_ccw['asu_sa_xx_lin'] = abs(round(compute_hysteresis_and_linearity(df_cw_calib, df_ccw_calib,  col_sas= 'SAS', col_ref='Ref_IS', fit_range_deg=360)[2], 3))
        
        # K-Factor
        asu_sas_ccw['asu_sa_xx_kfct']  = abs(round(find_min_max ((((21*df_cw_calib['M1'] /65536*360 - 40*df_cw_calib['VA']) /360) + 0.5)%1 - 0.5), 3))
        asu_sas_cw['asu_sa_xx_kfct']   = abs(round(find_min_max ((((21*df_ccw_calib['M1']  /65536*360 - 40*df_ccw_calib['VA']) /360) + 0.5)%1 - 0.5) ,3))
        
        ######################################## ASU SAS NOISE ###################################################################################################
        
        # def calculate_asu_noise (raw_json):
        #
        #     def load_noise_json(raw_data):
        #         """
        #         Loads JSON and extracts DAQ noise data (sici)
        #         into a single pandas DataFrame.
        #         """
        #         data = raw_data["log"]["daq"]["noise"]["sici"]
        #
        #         headers = [
        #             "itr_cnt",
        #             "time",
        #             "ref_angle_is",
        #             "ref_angle_os",
        #             "ind_1",
        #             "ind_2",
        #             "mag_1",
        #             "mag_2"
        #         ]
        #
        #         expected_len = len(headers)
        #
        #         if not all(len(row) == expected_len for row in data):
        #             raise ValueError("Row length does not match header definition")
        #
        #         df = pd.DataFrame(data, columns=headers)
        #
        #         return df
        #
        #     df = load_noise_json (raw_json)
        #
        #     return  df
        #
        #
        # try:
        #     df = calculate_asu_noise (raw_json)
        #
        #     df_noise = process_df_indices(df)
        #
        #     df_noise = interpolate_df_data(df_noise, stiffness_dict)
        #
        #     df_noise['VA'] = 30*(round((2*(df_noise['IC1_calc_A1'].astype(int) & 0xFFFF)/65536 -   \
        #                                    3*(df_noise['IC1_calc_A2'].astype(int) & 0xFFFF)/65536),0)%3) + ((df_noise['IC1_calc_A1'].astype(int) & 0xFFFF)/65536*360)/12
        #
        #
        #     df_noise['SAS']  = (90*(19*(round((21*(df_noise['M1']/65536*360) - 40*df_noise['VA'])/360,0))%21) +  \
        #                                         df_noise['VA'] +945)%1890 - 945
        #
        #     asu_sas['asu_sa_xx_noise'] = round(np.ptp(df_noise['SAS']),3)
        #
        # except:
        #
        #     print ("Noise data not available!")
        #
        #     asu_sas['asu_sa_xx_noise'] = None
            
        ############################################# Writes the json parameters #################################################################################    
        defined_order_asu_tq = [
                # 'asu_tq_i1_errmax',
                # 'asu_tq_i2_errmax',
                # 'asu_tq_ix_errmax_avg',
                #
                # 'asu_tq_i1_errptp',
                # 'asu_tq_i2_errptp',
                # 'asu_tq_ix_errptp_avg',
                
                'asu_tq_i1_lfr',
                'asu_tq_i2_lfr',
                'asu_tq_ix_lfr_avg',
                
                'asu_tq_i1_hfr',
                'asu_tq_i2_hfr',
                'asu_tq_ix_hfr_avg',
                
                'asu_tq_i1_mse',
                'asu_tq_i2_mse',
                'asu_tq_ix_mse_avg',
                
                'asu_tq_i1_vhf',
                'asu_tq_i2_vhf',
                'asu_tq_ix_vhf_avg'
                
                # 'asu_tq_ix_c2cmax'
            ]
        
        df_asu_tq_performance = combine_param_dicts(cw_dict=asu_trq_cw, ccw_dict=asu_trq_ccw, single_dict=None, defined_order=defined_order_asu_tq)
        df_asu_tq_performance = add_max_error_column(df_asu_tq_performance, cols=('cw', 'ccw', 'single'), out_col='max_error')
        
        defined_order_asu_sas = [
        
            
            'asu_sa_xx_errmax',
            # 'asu_sa_xx_errptp',
            
            'asu_sa_xx_hyst', 
            'asu_sa_xx_lin', 
            'asu_sa_xx_kfct'
            
            # 'asu_sa_xx_noise'
        ]
        
        df_asu_sas_performance = combine_param_dicts(cw_dict=asu_sas_cw , ccw_dict=asu_sas_ccw , single_dict=asu_sas, defined_order=defined_order_asu_sas)
        df_asu_sas_performance = add_max_error_column(df_asu_sas_performance, cols=('cw', 'ccw', 'single'), out_col='max_error')
        
        raw_json = write_asu_param_max_from_df(json_path, raw_json,  df_asu_tq_performance, value_col='max_error')
        raw_json = write_asu_param_max_from_df(json_path, raw_json,  df_asu_sas_performance, value_col='max_error')

        asu_params = {k: v for k, v in raw_json['log']['param'].items() if k.startswith('asu')}
        print(f"\nasu params: {asu_params}")
        print("\nFINISH STEP 3")
        
        if plot_results == True:
            import matplotlib.pyplot as plt
        
            fig, ax = plt.subplots(5, 2, sharey=False, sharex=True,  figsize=(18,15))
            ax[0][0].set_title('IC1 A1')
            ax[0][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_1_off']/65536*30)
            ax[0][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_1_off']/65536*30)
            
            ax[0][1].set_title('IC1 A2')
            ax[0][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC1_AGL_2_off']/65536*45)
            ax[0][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC1_AGL_2_off']/65536*45)
            
            ax[1][0].set_title('IC2 A1')
            ax[1][0].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_1_off']/65536*30)
            ax[1][0].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_1_off']/65536*30)
            
            ax[1][1].set_title('IC2 A2')
            ax[1][1].plot(df_cw_calib['Ref_IS'], df_cw_calib['IC2_AGL_2_off']/65536*45)
            ax[1][1].plot(df_ccw_calib['Ref_IS'], df_ccw_calib['IC2_AGL_2_off']/65536*45)
            
            ax[2][0].set_title('IC1 T')
            ax[2][0].plot(df_t_cw['Ref_IS'], df_t_cw['IC1_T'])
            ax[2][0].plot(df_t_ccw['Ref_IS'], df_t_ccw['IC1_T'])
            
            ax[2][1].set_title('IC2 T')
            ax[2][1].plot(df_t_cw['Ref_IS'], df_t_cw['IC2_T'])
            ax[2][1].plot(df_t_ccw['Ref_IS'], df_t_ccw['IC2_T'])
            
            # ax[3][0].set_title('SAS')
            # ax[3][0].plot( df_cw_calib['Ref_IS'],  df_cw_calib['SAS'])
            # ax[3][0].plot( df_ccw_calib['Ref_IS'],  df_ccw_calib['SAS'])
            
            ax[3][0].set_title('M1 Main Gear Ref')
            ax[3][0].plot( df_cw_calib['Ref_IS'],  df_cw_calib['M1'])
            ax[3][0].plot( df_ccw_calib['Ref_IS'],  df_ccw_calib['M1'] )
            
            ax[3][1].set_title('SAS Error')
            ax[3][1].plot( df_cw_calib['Ref_IS'],  df_cw_calib['SAS_err'])
            ax[3][1].plot( df_ccw_calib['Ref_IS'],  df_ccw_calib['SAS_err'])
            
            # ax[4][1].set_title('VA')
            # ax[4][1].plot( df_cw_calib['Ref_IS'],   df_cw_calib['VA'])
            # ax[4][1].plot( df_ccw_calib['Ref_IS'],   df_ccw_calib['VA'])
            
            ax[4][1].set_title('K factor')
            ax[4][1].plot( df_cw_calib['Ref_IS'],   ((((21*df_cw_calib['M1'] /65536*360 - 40*df_cw_calib['VA']) /360) + 0.5)%1 - 0.5))
            ax[4][1].plot( df_ccw_calib['Ref_IS'],  ((((21*df_ccw_calib['M1'] /65536*360 - 40*df_ccw_calib['VA']) /360) + 0.5)%1 - 0.5))
            
            df_cw['M1_err'] = ( -df_cw_calib['M1']/65536*360 +  df_cw_calib['Ref_IS']*80/42 + 180)%360 - 180
            df_ccw['M1_err'] = (-df_ccw_calib['M1']/65536*360 +  df_ccw_calib['Ref_IS']*80/42  + 180)%360 - 180
            
            ax[4][0].set_title('M1 Error Main Gar Ref')
            ax[4][0].plot(df_cw['Ref_IS'],  df_cw['M1_err'])
            ax[4][0].plot(df_ccw['Ref_IS'],  df_ccw['M1_err'])
    
            fig.tight_layout()
        
        return raw_json, df_asu_tq_performance, df_asu_sas_performance


    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {e}")
        traceback.print_exc()

