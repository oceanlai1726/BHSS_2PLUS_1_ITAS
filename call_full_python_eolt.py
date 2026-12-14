# -*- coding: utf-8 -*-
"""
Created on Fri July 10 10:16:09 2026
@author: Iliya Serkyov Bourns Electronics GmbH
"""
import os
import hashlib
import ujson
import numpy as np
from Step1_calc_calibr_param import calc_calib_working_reg, __S1_version__, __S1_latest_update__
from Step2_virtually_calibrate_asu import perform_virtual_calib_asu, __S2_version__, __S2_latest_update__
# from Step3_calc_asu_performance import calculate_asu_performance, __S3_version__, __S3_latest_update__
# from Step4_calc_tsu_performance import calculate_tsu_performance, __S4_version__, __S4_latest_update__
from optimization_code import __O1_version__ ,  __O1_latest_update__


json_path = r"C:\Users\oceanl\Desktop\test data\2+1 5EA新品\35044765943504017350A03092600001284_6A995727.json"


with open(json_path, "r") as f:
    raw_json = ujson.loads(f.read())

# ===================== SHA256  =====================
def get_file_sha256(file_path: str) -> str:
    sha256_obj = hashlib.sha256()
    with open(file_path, "rb") as f:
        chunk = f.read(4096)
        while chunk:
            sha256_obj.update(chunk)
            chunk = f.read(4096)
    return sha256_obj.hexdigest()


def check_step_file_valid(step_filename: str, build_info: dict) -> tuple[bool, int]:
    """
    """

    enable_check = build_info.get("enable_step_hash_check", False)
    if not enable_check:
        print(f"\n【Global off】Skip {step_filename}Hash integrity check")
        return True, 0

    err_code_map = {
        "Step1_calc_calibr_param.py": 1030,
        "Step2_virtually_calibrate_asu.py": 1036,
        "Step3_calc_asu_performance.py": 1036,
        "Step4_calc_tsu_performance.py": 1040,
    }
    err_code = err_code_map.get(step_filename, 9999)


    standard_hash_dict = build_info.get("step_hash", {})
    standard_hash = standard_hash_dict.get(step_filename, "unknown")
    if standard_hash == "unknown":
        print(f"\n【debug mode】skip{step_filename} Hash integrity check")
        return True, 0


    base_dir = os.path.dirname(os.path.abspath(__file__))
    step_full_path = os.path.join(base_dir, step_filename)

    # 校验文件是否存在
    if not os.path.exists(step_full_path):
        print(f"\n【FATAL ERROR】Missing file: {step_full_path}")
        return False, err_code

    # 实时计算当前磁盘文件哈希
    current_hash = get_file_sha256(step_full_path)

    # 哈希比对
    if current_hash != standard_hash:
        print(f"\n【FATAL ERROR】{step_filename}: The document has been tampered with / The versions do not match!!!")
        print(f"standard_hash: {standard_hash}")
        print(f"current_hash: {current_hash}")
        return False, err_code

    print(f"\n【PASS】{step_filename} Hash integrity check")
    return True, 0


def load_build_info(filename="build-info.json"):
    """
    Reads the build info JSON file and returns it as a dictionary.
    Falls back to basic metadata if the file is missing or corrupted.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(base_dir, "helpers", filename)
    
    try:
        # We open as "rb" (read bytes) because orjson processes raw bytes incredibly fast
        with open(file_path, "rb") as f:
            return ujson.loads(f.read())
            
    except FileNotFoundError:
        return {
            "project_name": "unknown",
            "build_version": "unknown-dev",
            "error": "build-info.json file not found",
            "step_hash": {}
        }
    
    except ujson.JSONDecodeError:
        return {
            "project_name": "my-five-scripts",
            "build_version": "unknown-corrupt",
            "error": "Failed to parse build-info.json",
            "step_hash": {}
        }


build_info_json = load_build_info("build-info.json")
__sys_version__ = build_info_json['build_version']
__latest_update__ = build_info_json['build_timestamp']
python_version = build_info_json['python_version']
ci_number = build_info_json['CI_number']

# INPUT FILE


print("=" * 60)
print(f" SYSTEM VERSION: v{__sys_version__} (Released: {__latest_update__})")
print("=" * 60)
print(f"{'Pipeline':<32} | {'Version':<8} | {'Last Updated':<12}")
print("-" * 60)
print(f"{'Step 1: Calc Calibr Param':<32} | v{__S1_version__:<7} | {__S1_latest_update__}")
print(f"{'Step 1: Calibration Optimizer':<32} | v{__O1_version__:<7} | {__O1_latest_update__}")
print(f"{'Step 2: Virtually Calibrate ASU':<32} | v{__S2_version__:<7} | {__S2_latest_update__}")
# print(f"{'Step 3: Calc ASU Performance':<32} | v{__S3_version__:<7} | {__S3_latest_update__}")
# print(f"{'Step 4: Calc TSU Performance':<32} | v{__S4_version__:<7} | {__S4_latest_update__}")
print("=" * 60)

# HELPER FUNCTION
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
                    
                    print ("key error")
                    avg_dict[ic][adc][key] = None
                except (ValueError, TypeError):
                    avg_dict[ic][adc][key] = "Error"
                
    return avg_dict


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


def write_custom_json_inplace(json_path, data, adc_dict):
    """
    Modifies an already-loaded JSON dict by replacing the content
    at a given key with register data.

    Args:
        data (dict): JSON data already loaded in memory
        adc_dict (dict): ADC data
    """

    # -------------------------------------------------
    # Ensure required hierarchy exists
    # -------------------------------------------------
    data['log'].setdefault('calib_data', {})

    # -------------------------------------------------
    # Build the register list
    # -------------------------------------------------
    for ic in ['IC1', 'IC2']:
        
        reg118_value = "10291" if ic == "IC1" else "18483"
        
        registers = [
            ["118", "sent_spc_custom_reg", reg118_value],
            ["119", "sent_spc_slope_reg", "11"],
            ["120", "coil_cfg_reg", "67"],
            ["121", "ssm_custom1_reg", "0"],
            ["122", "ssm_custom2_reg", "0"],
            ["123", "ssm_custom3_reg", "0"],
            ["124", "vect_lim1_reg", "65280"],
            ["125", "vect_lim2_reg", "65280"],
            ["126", "offset_x1_reg", str(adc_dict[ic]['ADC1']['DC_ADC_X'])],
            ["127", "offset_y1_reg", str(adc_dict[ic]['ADC1']['DC_ADC_Y'])],
            ["128", "offset_x2_reg", str(adc_dict[ic]['ADC2']['DC_ADC_X'])],
            ["129", "offset_y2_reg", str(adc_dict[ic]['ADC2']['DC_ADC_Y'])],
            ["130", "adc_gain_reg",
             str((adc_dict[ic]['ADC2']['GAIN_Y'] << 8) | adc_dict[ic]['ADC1']['GAIN_Y'])],
            ["131", "adc_orto_gain",
             str((adc_dict[ic]['ADC2']['ORTO_Y'] << 8) | adc_dict[ic]['ADC1']['ORTO_Y'])],
            ["132", "angle_offset1_reg", "0"],
            ["133", "angle_offset2_reg", "0"],
            ["134", "torque_offset_reg", "0"],
            ["135", "torque_stiffness_reg", "1432"],
        ]
    
        # -------------------------------------------------
        # Overwrite or create the requested key
        # -------------------------------------------------
        if ic=='IC1':
            data['log']['calib_data']['i1'] = registers
        elif ic=='IC2':
            data['log']['calib_data']['i2'] = registers
            
    #Note: 'wb' mode is required as orjson outputs bytes.
    with open(json_path, 'wb') as f:
        #Removes OPT_INDENT_2 entirely
       #f.write(orjson.dumps(data, option=orjson.OPT_APPEND_NEWLINE | orjson.OPT_SERIALIZE_NUMPY))
        f.write(ujson.dumps(convert(data)).encode("utf-8"))
        f.write(b"\n")
       
       
    return data


def write_system_versions_inplace(json_path: str, data: dict, python_ver, pipeline_ver, ci_number):
    """Modifies an already-loaded JSON dict by injecting python and build pipeline 
    versions, then dumps it to a file using orjson.

    Args:
        json_path (str): Path to the output JSON file.
        data (dict): The main JSON data dict already loaded in memory.
        build_info_json (dict): Dictionary containing build and version strings.
            Expected keys: 'python_version', 'build_version', 'build_timestamp'
    """
    
    # Combine pipeline version and timestamp (or adjust this formatting if needed!)
    #pipeline_ver = f"{sys_version}"

    # Ensure the deep nested hierarchy exists safely: log -> trace -> testsystem
    log_node = data.setdefault("log", {})
    trace_node = log_node.setdefault("trace", {})
    testsystem_node = trace_node.setdefault("testsystem", {})

    # Write the values to the exact requested keys
    testsystem_node["Python_version"] = python_ver
    testsystem_node["Bourns_Python_pipeline_version"] = pipeline_ver
    testsystem_node["CI_Number"] = ci_number

    # Write to file using orjson ('wb' mode is required as orjson outputs bytes)
    with open(json_path, "wb") as f:
        #f.write(orjson.dumps(data, option=orjson.OPT_APPEND_NEWLINE | orjson.OPT_SERIALIZE_NUMPY))
        f.write(ujson.dumps(convert(data)).encode("utf-8"))
        f.write(b"\n")
    return data

############################################ STEP 1 ASU #################################################################################


#
#
# tsu_exists = False
# try:
#     tsu_data = raw_json.get('log', {}).get('daq', {}).get('tsu')
#     tsu_exists = tsu_data is not None
#     print(f"tsu_exists value: {tsu_exists}")
# except Exception as e:
#     print(f"An error occurred while checking the tsu field.: {str(e)}")
#     tsu_exists = False
#
# rsu_exists = False
# try:
#     rsu_data = raw_json.get('log', {}).get('daq', {}).get('rsu')
#     rsu_exists = rsu_data is not None
#     print(f"rsu_exists value: {rsu_exists}")
# except Exception as e:
#     print(f"An error occurred while checking the rsu field.: {str(e)}")
#     rsu_exists = False
#t1 = time.time()
#t_step0 = t1 - t0

step1_file = "Step1_calc_calibr_param.cp311-win_amd64.pyd"
step1_pass, err_code = check_step_file_valid(step1_file, build_info_json)
if not step1_pass:
    
    raw_json.setdefault("log", {}).setdefault("calib_data", {})["exit code"] = err_code
    raise SystemExit(f"【Exit】{step1_file} Integrity check failed!!!err_code：{err_code}")

try:
    print("\nSTART STEP 1")
    adc_dict_CW, raw_json, error  = calc_calib_working_reg(json_path, raw_json, 'cw', inductive_ICs=2)
    adc_dict_CCW, raw_json, error = calc_calib_working_reg(json_path, raw_json, 'ccw', inductive_ICs=2)
    print("FINISH STEP 1")
except Exception as e:
    print(f"Step 1 fail reason: {e}")
    raw_json.setdefault("log", {}).setdefault("calib_data", {})["exit code"] = 3030

adc_dict = process_ic_averages(adc_dict_CW, adc_dict_CCW)
raw_json = write_custom_json_inplace(json_path, raw_json, adc_dict)
raw_json = write_system_versions_inplace(json_path, raw_json, python_version, __sys_version__, ci_number)


step2_file = "Step2_virtually_calibrate_asu.cp311-win_amd64.pyd"
step2_pass, err_code = check_step_file_valid(step2_file, build_info_json)
if not step2_pass:
    raw_json.setdefault("log", {}).setdefault("calib_data", {})["exit code"] = err_code
    raise SystemExit(f"【Exit】{step2_file} Integrity check failed!!!err_code：{err_code}")

# STEP 2 – VIRTUAL CALIBRATION ASU - Determines the angle offsets of inductive and magnetic signals
try:
    raw_json = perform_virtual_calib_asu(json_path, adc_dict, raw_json, plot_results = False)
except Exception as e:
    print(f"Step 2 fail reason: {e}")
    raw_json['log']['calib_data']['exit code'] = 3036

print ('\nIC1 ADC1:',adc_dict['IC1']['ADC1'])
print ('IC1 ADC2:',adc_dict['IC1']['ADC2'],'\n')

print ('IC2 ADC1:',adc_dict['IC2']['ADC1'])
print ('IC2 ADC2:',adc_dict['IC2']['ADC2'],'\n')

print ('IC1 Inductive A1 Offset:', adc_dict['IC1']['Angle_1_offset'])
print ('IC1 Inductive A2 Offset:',adc_dict['IC1']['Angle_2_offset'])

if 'M1_offset' in adc_dict:
    print ('\nHall Angle Offset:',adc_dict['M1_offset'])

print ('\nIC2 Inductive A1 Offset:', adc_dict['IC2']['Angle_1_offset'])
print ('IC2 Inductive A2 Offset:',adc_dict['IC2']['Angle_2_offset'])

# ############################################ STEP 3 RSU #################################################################################
# rsu_exists = False
# cw_exists  = False
# ccw_exists = False
#
# try:
#     rsu_data = raw_json.get("log", {}).get("daq", {}).get("rsu", {})
#     print(rsu_data)
#     cw_exists = "cw" in rsu_data and rsu_data["cw"] is not None
#     ccw_exists = "ccw" in rsu_data and rsu_data["ccw"] is not None
#
#     rsu_exists = cw_exists and ccw_exists
#
# except Exception as e:
#     print("\nRSU data not available, skipping step 3!")
#     rsu_exists = False

# if rsu_exists:
#     step3_file = "Step3_calc_asu_performance.cp311-win_amd64.pyd"
#     step3_pass, err_code = check_step_file_valid(step3_file, build_info_json)
#     if not step3_pass:
#         raw_json.setdefault("log", {}).setdefault("calib_data", {})["exit code"] = err_code
#         raise SystemExit(f"【Exit】{step3_file} Integrity check failed!!!err_code：{err_code}")
#
#     # STEP 3 – ASU PERFORMANCE
#     try:
#         raw_json, df_asu_tq_performance, df_asu_sas_performance = calculate_asu_performance(json_path, raw_json, adc_dict, plot_results=False)
#     except Exception as e:
#         print(f"Step 3 fail reason: {e}")
#         raw_json['log']['calib_data']['exit code'] = 3036
#
# else:
#     print(f"rsu section is null or does not exist, skip Step 3")


# ############################################ STEP 4 TSU #################################################################################

# tsu_exists = False
# cw_exists  = False
# ccw_exists = False
#
# try:
#     tsu_data = raw_json.get("log", {}).get("daq", {}).get("tsu", {})
#
#     print(tsu_data)
#
#     cw_exists = "cw" in tsu_data and tsu_data["cw"] is not None
#     ccw_exists = "ccw" in tsu_data and tsu_data["ccw"] is not None
#
#     tsu_exists = cw_exists and ccw_exists
#
# except Exception as e:
#     print("\nTSU data not available, skipping step 4!")
#     tsu_exists = False

# if tsu_exists:
#     step4_file = "Step4_calc_tsu_performance.cp311-win_amd64.pyd"
#     step4_pass, err_code = check_step_file_valid(step4_file, build_info_json)
#     if not step4_pass:
#         raw_json.setdefault("log", {}).setdefault("calib_data", {})["exit code"] = err_code
#         raise SystemExit(f"【Exit】{step4_file} Integrity check failed!!!err_code：{err_code}")
#
#     try:
#         raw_json, df_tsu_tq_performance = calculate_tsu_performance(json_path, raw_json, plot_results=False)
#     except Exception as e:
#          print(f"Step 4 fail reason: {e}")
#          raw_json['log']['calib_data']['exit code'] = 4030
# else:
#     print(f"tsu section is null or does not exist, skip Step 4")
#
# with open(json_path, "w", encoding="utf-8") as f:
#     ujson.dump(raw_json, f, indent=2)