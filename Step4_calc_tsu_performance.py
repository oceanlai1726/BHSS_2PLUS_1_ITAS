# -*- coding: utf-8 -*-
"""
Created on Monday December 15 16:16:09 2025
@author: Iliya Serkyov Bourns Electronics GmbH
"""
import numpy as np
import traceback
import ujson
import pandas as pd
from scipy import stats, interpolate
import warnings
from pathlib import Path
from datetime import datetime
warnings.filterwarnings("ignore")

script_path = Path(__file__)

__S4_version__  = "1.0.0"
__S4_latest_update__= datetime.fromtimestamp(script_path.stat().st_mtime).strftime('%b %d, %Y at %H:%M')


def find_min_max (signal):
    
    if abs(min(signal))> abs(max(signal)):
        return np.min(signal)
    else:
        return np.max(signal)


def load_and_format_json(raw_data, direction):

    # Get data (already parsed → FAST )
    data_raw = raw_data["log"]["daq"]["tsu"][direction]
    headers = raw_data["log"]["daq"]["tsu"]["header"]

    if isinstance(data_raw, str):
        data = ujson.loads(data_raw)
    else:
        data = data_raw

    # Convert to NumPy once 
    arr = np.asarray(data)

    # Column 0 = signal id
    signal_ids = arr[:, 0]

    # Signal mapping
    signal_map = {
        0: "trq",
        1: "adc1_x",
        2: "adc1_y",
        3: "adc2_x",
        4: "adc2_y"
    }

    # Split BEFORE DataFrame  (huge win)
    dfs = {}

    for sid, name in signal_map.items():
        mask = (signal_ids == sid)
        sub_arr = arr[mask]

        # create DataFrame only for this signal
        dfs[name] = pd.DataFrame(
            sub_arr,
            columns=headers[:sub_arr.shape[1]]
        )

    # Optional: create full df only if really needed
    df = pd.DataFrame(arr, columns=headers[:arr.shape[1]])

    return df


def process_df_indices(df):
    # 1. Convert to i16
    #df = df.copy()
    for col in ['ind_1', 'ind_2']:
        df[col] = df[col].astype(np.int16)
    
    # 2. Pivot both ind columns
    pivoted = df.pivot(index='time', columns='itr_cnt', values=['ind_1', 'ind_2'])

    # 3. Create a custom mapping for the iterations
    # Map: {itr_number: custom_suffix}
    itr_map = {
        0: "T",
        1: "adc1_x",
        2: "adc1_y",
        3: "adc2_x",
        4: "adc2_y"
    }

    # 4. Flatten columns with your specific naming logic
    new_cols = []
    for val_col, itr_num in pivoted.columns:
        prefix = "IC1" if val_col == "ind_1" else "IC2"
        suffix = itr_map.get(int(itr_num), f"itr_{itr_num}")
        new_cols.append(f"{prefix}_{suffix}")
    
    pivoted.columns = new_cols

    # 5. Get reference angles and rename them
    angles = df.groupby('time')[['ref_angle_is', 'ref_angle_os']].first()
    angles = angles.rename(columns={
        'ref_angle_is': 'Ref_IS',
        'ref_angle_os': 'Ref_OS'
    })

    # 6. Combine and Reset Index
    result = angles.join(pivoted).reset_index()

    return result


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
        
        # Based on the image, the register name is at index [1] 
        # and the value is at index [2] of the 17th array element.
        ic1_val = memory['ind1_regs'][17][2]
        ic2_val = memory['ind2_regs'][17][2]
        
        return {
            "IC1_stiffness": int(ic1_val),
            "IC2_stiffness": int(ic2_val)
        }, raw
        
    except (KeyError, IndexError, ValueError) as e:
        print(f"Error: Structure of JSON does not match expectations. {e}")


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


def calculate_gain_error(ref_angle, trq_signal):
    slope, _, _, _, _ = stats.linregress(-ref_angle, trq_signal)
    #print (f'slope value: {slope}')
    return (slope - 1)*100   # in percentage


def calculate_hysteresis(x_cw, y_cw, x_ccw, y_ccw, fit_range):
    mask_cw = (x_cw >= fit_range[0]) & (x_cw <= fit_range[1])
    mask_ccw = (x_ccw >= fit_range[0]) & (x_ccw <= fit_range[1])
    slope_cw, intercept_cw, *_ = stats.linregress(x_cw[mask_cw], y_cw[mask_cw])
    slope_ccw, intercept_ccw, *_ = stats.linregress(x_ccw[mask_ccw], y_ccw[mask_ccw])
    x_vals = np.linspace(fit_range[0], fit_range[1], 200)
    y_cw_line = intercept_cw + slope_cw * x_vals
    y_ccw_line = intercept_ccw + slope_ccw * x_vals
    return np.max(np.abs(y_cw_line - y_ccw_line))


def calculate_symmetric_error(ref_angles_cw, diff_out_cw, ref_angles_ccw, diff_out_ccw, nmr_limit):
    def compute_error(ref_angles, diff_out, eval_limit, nmr_limit):
        # 1. SRS Requirement (SR_1448): BFL is calculated over the NMR range
        bfl_mask = (ref_angles >= -nmr_limit) & (ref_angles <= nmr_limit)
        slope, intercept, _, _, _ = stats.linregress(ref_angles[bfl_mask], diff_out[bfl_mask])
        
        # 2. Linear correction (SR_7668)
        diff_out_corr = diff_out - intercept - slope * ref_angles + ref_angles
        
        # 3. Filter for the evaluation range (e.g., CMR)
        eval_mask = (ref_angles >= -eval_limit) & (ref_angles <= eval_limit)
        df = pd.DataFrame({'ref': ref_angles[eval_mask], 'corr': diff_out_corr[eval_mask]}).sort_values('ref')

        df_neg = df[df['ref'] < 0].copy()
        df_pos = df[df['ref'] > 0].copy()

        if df_pos.empty or df_neg.empty:
            return np.nan

        # 4. Interpolate on symmetric grid
        ref_max = min(df_pos['ref'].max(), -df_neg['ref'].min())
        ref_grid = np.linspace(0, ref_max, num=min(len(df_pos), len(df_neg)))

        f_pos = interpolate.interp1d(df_pos['ref'], df_pos['corr'], fill_value="extrapolate")
        f_neg = interpolate.interp1d(-df_neg['ref'], df_neg['corr'], fill_value="extrapolate")

        corr_pos = f_pos(ref_grid)
        corr_neg = f_neg(ref_grid)

        # 5. SRS Formula (SR_1550): ref - (f(x) - f(-x)) / 2
        # Note: corr_neg is f(-x). The formula is ref - (corr_pos - (-corr_neg))/2? 
        # No, the SRS says: diff_ref - ( -f(-ref) + f(ref) ) / 2
        sym_err = ref_grid - (corr_pos - corr_neg) / 2

        return float(np.nanmax(np.abs(sym_err)))

    # Evaluate CW and CCW
    # You can now call this for CMR or NMR while keeping the BFL anchored to NMR
    err_cw = compute_error(ref_angles_cw, diff_out_cw, nmr_limit, nmr_limit)
    err_ccw = compute_error(ref_angles_ccw, diff_out_ccw, nmr_limit, nmr_limit)

    return round(err_cw, 3), round(err_ccw, 3)


def calculate_asymmetric_error(ref_angles_cw, diff_out_cw, ref_angles_ccw, diff_out_ccw, cmr, nmr):
    """
    Calculates asymmetric error for both CW and CCW directions across CMR and NMR.
    Formula per SRS: asym_err(x) = diff_out_corr(-x) + diff_out_corr(x)
    """
    def compute_direction_results(ref_angles, diff_out, cmr_limit, nmr_limit):
        # 1. SRS Requirement: Best Fit Line (BFL) must be calculated on the NMR range
        nmr_mask = (ref_angles >= -nmr_limit) & (ref_angles <= nmr_limit)
        ref_nmr = ref_angles[nmr_mask].values
        out_nmr = diff_out[nmr_mask].values
        
        if len(ref_nmr) < 2: return np.nan, np.nan
        
        slope, intercept, _, _, _ = stats.linregress(ref_nmr, out_nmr)
        
        # 2. Correct the entire dataset using the BFL
        # Formula: corrected = out - (slope*ref + intercept) + ref
        corr_all = diff_out - intercept - slope * ref_angles + ref_angles
        df_corr = pd.DataFrame({'ref': ref_angles, 'corr': corr_all}).sort_values('ref')

        def get_max_asym(limit):
            # Filter for the specific sub-range (CMR or NMR)
            mask = (df_corr['ref'] >= -limit) & (df_corr['ref'] <= limit)
            df_sub = df_corr[mask]
            
            df_neg = df_sub[df_sub['ref'] < 0].copy()
            df_pos = df_sub[df_sub['ref'] > 0].copy()
            
            if df_pos.empty or df_neg.empty: return np.nan
            
            # Interpolate both sides on a symmetric grid
            ref_max = min(df_pos['ref'].max(), -df_neg['ref'].min())
            grid = np.linspace(0, ref_max, num=min(len(df_pos), len(df_neg)))
            
            f_pos = interpolate.interp1d(df_pos['ref'], df_pos['corr'], fill_value="extrapolate")
            f_neg = interpolate.interp1d(-df_neg['ref'], df_neg['corr'], fill_value="extrapolate")
            
            # Formula per SR_1545: asym = f(-x) + f(x)
            asym_series = f_neg(grid) + f_pos(grid)
            return float(np.nanmax(np.abs(asym_series)))

        return get_max_asym(cmr_limit), get_max_asym(nmr_limit)

    # Calculate for both directions
    cw_cmr, cw_nmr = compute_direction_results(ref_angles_cw, diff_out_cw, cmr, nmr)
    ccw_cmr, ccw_nmr = compute_direction_results(ref_angles_ccw, diff_out_ccw, cmr, nmr)

    return round(cw_cmr, 4), round(cw_nmr, 4), round(ccw_cmr, 4), round(ccw_nmr, 4)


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


def write_tsu_param_max_from_df(json_path, raw_json, df, value_col='max_error'):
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


######################################## TORQUE CHECKS #####################################################################################
def calculate_tsu_performance(json_path, raw_json, plot_results):
    
    print("\nSTART STEP 4\n")

    try:
        # readout the programmed stiffness parameter
        stiffness_dict, raw_json = read_stiffness_from_json(json_path, raw_json)
        
        # read the TSU json measurement data
        df_idx_cw = load_and_format_json(raw_json, 'cw')
        df_idx_ccw = load_and_format_json(raw_json, 'ccw')
        
        # decompose the TSU json measurement data
        df_sep_cw = process_df_indices(df_idx_cw)
        df_sep_ccw = process_df_indices(df_idx_ccw)
        
        df_cw_calib = df_sep_cw.dropna(subset=["IC1_T", "IC2_T"], how="all")
        df_ccw_calib = df_sep_ccw.dropna(subset=["IC1_T", "IC2_T"], how="all")
        
        df_cw_calib['IC1_T_off']  =  df_cw_calib['IC1_T']  
        df_ccw_calib['IC1_T_off'] =  df_ccw_calib['IC1_T']     
        
        df_cw_calib['IC2_T_off']  =  df_cw_calib['IC2_T']  
        df_ccw_calib['IC2_T_off'] =  df_ccw_calib['IC2_T']     
            
        df_cw_16bit = df_cw_calib[['Ref_IS','Ref_OS', 'IC1_T_off', 'IC2_T_off']]
        df_ccw_16bit = df_ccw_calib[['Ref_IS','Ref_OS', 'IC1_T_off', 'IC2_T_off']]
        
        ic1_torque_range = 15/map_stiffness_to_float(stiffness_dict['IC1_stiffness']) # determines the torque range of IC1
        ic2_torque_range = 15/map_stiffness_to_float(stiffness_dict['IC2_stiffness']) # determines the torque range of IC2
    
        df_ccw_16bit['Tavg'] = (df_ccw_16bit['IC1_T_off'] + df_ccw_16bit['IC2_T_off'])/2 
        df_cw_16bit['Tavg']  = (df_cw_16bit['IC1_T_off']  + df_cw_16bit['IC2_T_off'])/2
        
        nmr_range = 4   # nominal measurement range see Calibration Manual BHSS 
        cmr_range = 2   # central measurement range see Calibration Manual BHSS 
        
        trq_max_range = ic1_torque_range
        
        tsu_trq_ccw = {}
        tsu_trq_cw  = {}
        tsu_trq = {}
        
        # Asummes the OS Rotor is rotating during this opeartion only
        df_tsu_cw   = df_cw_16bit[(df_cw_16bit['Ref_OS'] >= -nmr_range) & (df_cw_16bit['Ref_OS'] <= nmr_range)]
        df_tsu_ccw  = df_ccw_16bit[(df_ccw_16bit['Ref_OS'] >= -nmr_range) & (df_ccw_16bit['Ref_OS'] <= nmr_range)]
        
        df_tsu_cw['Tavg']  = (df_tsu_cw['IC1_T_off']  + df_tsu_cw['IC2_T_off'] )/2 
        df_tsu_ccw['Tavg'] = (df_tsu_ccw['IC1_T_off'] + df_tsu_ccw['IC2_T_off'])/2
        
        # Torque abs error 
        tsu_trq_cw['tsu_tq_i1_errmax'] = round(find_min_max ((df_tsu_cw['IC1_T_off']/65536*trq_max_range + df_tsu_cw['Ref_OS'])),3)
        
        tsu_trq_cw['tsu_tq_i2_errmax'] = round(find_min_max ((df_tsu_cw['IC2_T_off']/65536*trq_max_range + df_tsu_cw['Ref_OS'])),3)
        
        tsu_trq_cw['tsu_tq_ix_errmax_avg'] = round(find_min_max ((df_tsu_cw['Tavg']/65536*trq_max_range +  df_tsu_cw['Ref_OS'])),3)
        
        tsu_trq_ccw['tsu_tq_i1_errmax'] = round(find_min_max ((df_tsu_ccw['IC1_T_off']/65536*trq_max_range + df_tsu_ccw['Ref_OS'] )),3)
        
        tsu_trq_ccw['tsu_tq_i2_errmax'] = round(find_min_max ((df_tsu_ccw['IC2_T_off']/65536*trq_max_range + df_tsu_ccw['Ref_OS'])),3)
        
        tsu_trq_ccw['tsu_tq_ix_errmax_avg'] = round(find_min_max ((df_tsu_ccw['Tavg']/65536*trq_max_range + df_tsu_ccw['Ref_OS'] )),3)
        
        
        if plot_results == True:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(2,2, sharey=False, sharex=True,  figsize=(18,15))
            ax[0][0].set_title('IC1_T_after 0 offset and Ref Angle shift')
            ax[0][0].plot(df_cw_16bit['Ref_OS'], df_cw_16bit['IC1_T_off'])
            ax[0][0].plot(df_ccw_16bit['Ref_OS'], df_ccw_16bit['IC1_T_off'])
            
            ax[1][0].set_title('IC2_T_after 0 offset and Ref Angle shift')
            ax[1][0].plot(df_cw_16bit['Ref_OS'], df_cw_16bit['IC2_T_off'])
            ax[1][0].plot(df_ccw_16bit['Ref_OS'], df_ccw_16bit['IC2_T_off'])
            
            ax[0][1].set_title('IC1_T error')
            ax[0][1].plot(df_tsu_cw['Ref_OS'], (df_tsu_cw['IC1_T_off']/65536*trq_max_range + df_tsu_cw['Ref_OS']))
            ax[0][1].plot(df_tsu_ccw['Ref_OS'], (df_tsu_ccw['IC1_T_off']/65536*trq_max_range + df_tsu_ccw['Ref_OS']))
            
            ax[1][1].set_title('IC2_T error')
            ax[1][1].plot(df_tsu_cw['Ref_OS'], (df_tsu_cw['IC2_T_off']/65536*trq_max_range + df_tsu_cw['Ref_OS']))
            ax[1][1].plot(df_tsu_ccw['Ref_OS'], (df_tsu_ccw['IC2_T_off']/65536*trq_max_range + df_tsu_ccw['Ref_OS']))
            
            fig.tight_layout()
        
        # Torque ptp error
        tsu_trq_cw['tsu_tq_i1_errptp'] = round(np.ptp((df_tsu_cw['IC1_T_off']/65536*trq_max_range +  df_tsu_cw['Ref_OS'])),3)
        
        tsu_trq_cw['tsu_tq_i2_errptp'] = round(np.ptp((df_tsu_cw['IC2_T_off']/65536*trq_max_range + df_tsu_cw['Ref_OS'])),3)
        
        tsu_trq_cw['tsu_tq_ix_errptp_avg'] = round(np.ptp((df_tsu_cw['Tavg']/65536*trq_max_range + df_tsu_cw['Ref_OS'])),3)
        
        tsu_trq_ccw['tsu_tq_i1_errptp'] = round(np.ptp((df_tsu_ccw['IC1_T_off']/65536*trq_max_range + df_tsu_ccw['Ref_OS'] )),3)
        
        tsu_trq_ccw['tsu_tq_i2_errptp'] = round(np.ptp((df_tsu_ccw['IC2_T_off']/65536*trq_max_range + df_tsu_ccw['Ref_OS'])),3)
        
        tsu_trq_ccw['tsu_tq_ix_errptp_avg'] = round(np.ptp((df_tsu_ccw['Tavg']/65536*trq_max_range + df_tsu_ccw['Ref_OS'])),3)
        
        
        # Torque gain error
        tsu_trq_cw['tsu_tq_i1_gain'] = round(calculate_gain_error (df_tsu_cw['Ref_OS'], df_tsu_cw['IC1_T_off']/65536*trq_max_range), 3)
        
        tsu_trq_cw['tsu_tq_i2_gain'] = round(calculate_gain_error (df_tsu_cw['Ref_OS'], df_tsu_cw['IC2_T_off']/65536*trq_max_range), 3)
        
        tsu_trq_cw['tsu_tq_ix_gain_avg'] = round(calculate_gain_error (df_tsu_cw['Ref_OS'], df_tsu_cw['Tavg']/65536*trq_max_range), 3)
        
        
        tsu_trq_ccw['tsu_tq_i1_gain']    = round(calculate_gain_error (df_tsu_ccw['Ref_OS'], df_tsu_ccw['IC1_T_off']/65536*trq_max_range), 3)
        
        tsu_trq_ccw['tsu_tq_i2_gain']    = round(calculate_gain_error (df_tsu_ccw['Ref_OS'], df_tsu_ccw['IC2_T_off']/65536*trq_max_range), 3)
        
        tsu_trq_ccw['tsu_tq_ix_gain_avg'] = round(calculate_gain_error (df_tsu_ccw['Ref_OS'], df_tsu_ccw['Tavg']/65536*trq_max_range), 3)
        
        
        # Torque hysteresis error
        tsu_trq['tsu_tq_i1_hyst'] = round(calculate_hysteresis(df_tsu_cw['Ref_OS'],   df_tsu_cw['IC1_T_off']/65536*trq_max_range, 
                                                            df_tsu_ccw['Ref_OS'], df_tsu_ccw['IC1_T_off']/65536*trq_max_range, 
                                                            (-trq_max_range/2, trq_max_range/2)),3)
        
        tsu_trq['tsu_tq_i2_hyst'] = round(calculate_hysteresis(df_tsu_cw['Ref_OS'],   df_tsu_cw['IC2_T_off']/65536*trq_max_range, 
                                                            df_tsu_ccw['Ref_OS'], df_tsu_ccw['IC2_T_off']/65536*trq_max_range, 
                                                            (-trq_max_range/2, trq_max_range/2)),3)
        
        tsu_trq['tsu_tq_ix_hyst_avg'] = round(calculate_hysteresis(df_tsu_cw['Ref_OS'],   df_tsu_cw['Tavg']/65536*trq_max_range, 
                                                               df_tsu_ccw['Ref_OS'], df_tsu_ccw['Tavg']/65536*trq_max_range, 
                                                               (-trq_max_range/2, trq_max_range/2)),3)
        
        # Torque CH to CH max error
        tsu_trq_cw['tsu_tq_ix_c2cmax'] = round(find_min_max ((df_tsu_cw['IC1_T_off'] - df_tsu_cw['IC2_T_off'])/65536*trq_max_range), 3)
        tsu_trq_ccw['tsu_tq_ix_c2cmax'] = round(find_min_max ((df_tsu_ccw['IC1_T_off'] - df_tsu_ccw['IC2_T_off'])/65536*trq_max_range), 3)
        
        # Torque symmetry error
        tsu_trq_cw['tsu_tq_i1_symm'], tsu_trq_ccw['tsu_tq_i1_symm'] = calculate_symmetric_error(df_tsu_cw['Ref_OS'], 
                                                                                                df_tsu_cw['IC1_T_off']/65536*trq_max_range, 
                                                                                                df_tsu_ccw['Ref_OS'], 
                                                                                                df_tsu_ccw['IC1_T_off']/65536*trq_max_range, nmr_range)
        
        tsu_trq_cw['tsu_tq_i2_symm'], tsu_trq_ccw['tsu_tq_i2_symm'] = calculate_symmetric_error(df_tsu_cw['Ref_OS'], 
                                                                                                df_tsu_cw['IC2_T_off']/65536*trq_max_range, 
                                                                                                df_tsu_ccw['Ref_OS'], 
                                                                                                df_tsu_ccw['IC2_T_off']/65536*trq_max_range, nmr_range)
        
        tsu_trq_cw['tsu_tq_ix_symm_avg'], tsu_trq_ccw['tsu_tq_ix_symm_avg'] = calculate_symmetric_error(df_tsu_cw['Ref_OS'], 
                                                                                                df_tsu_cw['Tavg']/65536*trq_max_range, 
                                                                                                df_tsu_ccw['Ref_OS'], 
                                                                                                df_tsu_ccw['Tavg']/65536*trq_max_range, nmr_range)
        
        # Torque asymmetry cmr and nmr error
        
        tsu_trq_cw['tsu_tq_i1_asym_cmr'], tsu_trq_cw['tsu_tq_i1_asym_nmr'], \
        tsu_trq_ccw['tsu_tq_i1_asym_cmr'], tsu_trq_ccw['tsu_tq_i1_asym_nmr']   =  calculate_asymmetric_error(df_tsu_cw['Ref_OS'], 
                                                                                                             df_tsu_cw['IC1_T_off']/65536*trq_max_range,
                                                                                                             df_tsu_ccw['Ref_OS'], 
                                                                                                             df_tsu_ccw['IC1_T_off']/65536*trq_max_range, 
                                                                                                             cmr_range, nmr_range)
        
        tsu_trq_cw['tsu_tq_i2_asym_cmr'], tsu_trq_cw['tsu_tq_i2_asym_nmr'], \
        tsu_trq_ccw['tsu_tq_i2_asym_cmr'], tsu_trq_ccw['tsu_tq_i2_asym_nmr']   =  calculate_asymmetric_error(df_tsu_cw['Ref_OS'], 
                                                                                                             df_tsu_cw['IC2_T_off']/65536*trq_max_range,
                                                                                                             df_tsu_ccw['Ref_OS'], 
                                                                                                             df_tsu_ccw['IC2_T_off']/65536*trq_max_range, 
                                                                                                             cmr_range, nmr_range)
        tsu_trq_cw['tsu_tq_ix_asym_cmr_avg'], tsu_trq_cw['tsu_tq_ix_asym_nmr_avg'], \
        tsu_trq_ccw['tsu_tq_ix_asym_cmr_avg'], tsu_trq_ccw['tsu_tq_ix_asym_nmr_avg']   = calculate_asymmetric_error(df_tsu_cw['Ref_OS'], 
                                                                                                              df_tsu_cw['Tavg']/65536*trq_max_range, 
                                                                                                              df_tsu_ccw['Ref_OS'], 
                                                                                                              df_tsu_ccw['Tavg']/65536*trq_max_range, 
                                                                                                              cmr_range, nmr_range)
    
        ######################################## Noise #####################################################################################
        def calculate_tsu_noise (raw_json, trq_max_range):

            def wrap_uint16_mirror(series, threshold=65436):
                """
                对靠近uint16上限的数据做镜像翻转 65536‑X；小于阈值保持原值
                threshold: 大于该值，执行 65536‑x
                返回处理后的数组，min,max
                """
                arr = series.to_numpy().copy()
                mask = arr > threshold
                arr[mask] = 65536 - arr[mask]
                min_val = np.min(arr)
                max_val = np.max(arr)
                ptp_val = max_val - min_val
                return ptp_val
            
            def load_noise_json(raw_data):
                """
                Loads JSON and extracts DAQ noise data (sici)
                into a single pandas DataFrame.
                """
                data = raw_data["log"]["daq"]["noise"]["sici"]
            
                headers = [
                    "itr_cnt",
                    "time",
                    "ref_angle_is",
                    "ref_angle_os",
                    "ind_1",
                    "ind_2",
                    "mag_1",
                    "mag_2"
                ]
            
                expected_len = len(headers)
            
                if not all(len(row) == expected_len for row in data):
                    raise ValueError("Row length does not match header definition")
            
                df = pd.DataFrame(data, columns=headers)
            
                return df
            
            df = load_noise_json (raw_json)
            
            df_noise = df[df["itr_cnt"] == 0].iloc[2:]

            # print(f"df_noise ic1 raw data before mirror: {df_noise['ind_1']}")
            # print(f"df_noise ic2 raw data before mirror: {df_noise['ind_2']}")

            ptp_ic1 = wrap_uint16_mirror(df_noise['ind_1'], threshold=65436)
            ptp_ic2 = wrap_uint16_mirror(df_noise['ind_2'], threshold=65436)
            
            noise_ic1 = ptp_ic1/65536*trq_max_range
            noise_ic2 = ptp_ic2/65536*trq_max_range
            # print(f"df_noise ic1: {df_noise['ind_1']}")

            # print("===== NOISE DEBUG INFO =====")
            # print(f"df_noise ic1 raw data after mirror: {df_noise['ind_1']}")
            # print(f"df_noise ic2 raw data  after mirror: { df_noise['ind_2']}")
            # print(f"ind_1(after mirror) ->  ptp:{ptp_ic1}, noise_ic1:{noise_ic1:.4f}")
            # print(f"ind_2(after mirror) ->  ptp:{ptp_ic2}, noise_ic2:{noise_ic2:.4f}")
            # print("=============================\n")

            return noise_ic1, noise_ic2


        noise_ic1, noise_ic2 = calculate_tsu_noise(raw_json, trq_max_range)

        tsu_trq['tsu_tq_i1_noise'] = noise_ic1
        tsu_trq['tsu_tq_i2_noise'] = noise_ic2
        
        #################################### VCC and ICC Readout #######################################################################################
        
        def readout_vcc_icc (raw_data):
            """
            Loads JSON and extracts DAQ vcc icc data
            """
            data = raw_data["log"]["daq"]["static"]["power"]
            
            vcc = data["vcc"]
            icc = data["icc"]
        
            return vcc, icc
        
        try:    
            tsu_trq['sta_xx_i1_vcc'], tsu_trq['sta_xx_i1_icc'] = readout_vcc_icc(raw_json)
            
        except:
            print ('Static power data not available!')
########################################################################################################################################################       
        
        defined_order_tsu_tq= [
            'sta_xx_i1_icc',
            'sta_xx_i1_vcc',
            
            'tsu_tq_i1_errmax',
            'tsu_tq_i2_errmax',
            'tsu_tq_ix_errmax_avg',
            
            'tsu_tq_i1_errptp',
            'tsu_tq_i2_errptp',
            'tsu_tq_ix_errptp_avg',
            
            'tsu_tq_i1_gain',
            'tsu_tq_i2_gain',
            'tsu_tq_ix_gain_avg',
            
            'tsu_tq_i1_hyst',
            'tsu_tq_i2_hyst',
            'tsu_tq_ix_hyst_avg',
            
            'tsu_tq_i1_asym_cmr',
            'tsu_tq_i2_asym_cmr',
            'tsu_tq_ix_asym_cmr_avg',
            
            'tsu_tq_i1_asym_nmr',
            'tsu_tq_i2_asym_nmr',
            'tsu_tq_ix_asym_nmr_avg',
            
            'tsu_tq_i1_symm',
            'tsu_tq_i2_symm',
            'tsu_tq_ix_symm_avg',
        
            'tsu_tq_i1_noise',
            'tsu_tq_i2_noise',
            
            'tsu_tq_ix_c2cmax'

            ]
        
        df_tsu_tq_performance = combine_param_dicts(cw_dict=tsu_trq_cw, ccw_dict=tsu_trq_ccw, single_dict=tsu_trq, defined_order=defined_order_tsu_tq)
        df_tsu_tq_performance = add_max_error_column(df_tsu_tq_performance, cols=('cw', 'ccw', 'single'), out_col='max_error')
        
        raw_json = write_tsu_param_max_from_df(json_path, raw_json,  df_tsu_tq_performance, value_col='max_error') # writes the JSON file with the TSU performance parameters
        
        tsu_params = {k: v for k, v in raw_json['log']['param'].items() if k.startswith('tsu')}
        print(f"tsu params: {tsu_params}")

        print("\nFINISH STEP 4")

        return raw_json, df_tsu_tq_performance
    
    
    except Exception as e:
        print(f"ERROR: An unexpected error occurred: {e}")
        traceback.print_exc()

