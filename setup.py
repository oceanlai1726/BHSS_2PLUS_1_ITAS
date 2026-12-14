# setup.py 适配Python3.11，编译+Pyd哈希自动写入
from setuptools import setup
from Cython.Build import cythonize
import os
import sys
import hashlib
import json

current_dir = os.path.dirname(os.path.abspath(__file__))
build_info_path = os.path.join(current_dir, "helpers", "build-info.json")

# 1. 待编译的源码py文件
source_py_list = [
    "Step1_calc_calibr_param.py",
    "Step2_virtually_calibrate_asu.py",
    "Step3_calc_asu_performance.py",
    "Step4_calc_tsu_performance.py"
]
target_py = [os.path.join(current_dir, fname) for fname in source_py_list]

# 2. Python3.11 Windows编译后产出的pyd完整文件名（固定后缀cp311-win_amd64）
target_pyd_list = [
    "Step1_calc_calibr_param.cp311-win_amd64.pyd",
    "Step2_virtually_calibrate_asu.cp311-win_amd64.pyd",
    "Step3_calc_asu_performance.cp311-win_amd64.pyd",
    "Step4_calc_tsu_performance.cp311-win_amd64.pyd"
]
target_pyd_full = [os.path.join(current_dir, fname) for fname in target_pyd_list]


def get_file_sha256(file_path: str) -> str:
    """二进制文件通用SHA256计算，支持py/pyd"""
    sha256_obj = hashlib.sha256()
    with open(file_path, "rb") as f:
        chunk = f.read(4096)
        while chunk:
            sha256_obj.update(chunk)
            chunk = f.read(4096)
    return sha256_obj.hexdigest()


def generate_pyd_hash_dict() -> dict:
    """读取编译完成的pyd，生成哈希字典"""
    hash_dict = {}
    for pyd_path in target_pyd_full:
        pyd_name = os.path.basename(pyd_path)
        if os.path.exists(pyd_path):
            hash_dict[pyd_name] = get_file_sha256(pyd_path)
        else:
            hash_dict[pyd_name] = "FILE_MISSING"
            print(f"警告：未找到编译产物 {pyd_path}，请先执行编译命令")
    return hash_dict


def auto_write_buildinfo(hash_dict: dict):
    """自动更新build-info.json的step_hash字段"""
    if os.path.exists(build_info_path):
        with open(build_info_path, "r", encoding="utf-8") as f:
            build_data = json.load(f)
    else:
        build_data = {
            "project_name": "ZF_iTAS_1plus1",
            "build_version": "12th",
            "build_timestamp": "",
            "python_version": "3.11",
            "step_hash": {}
        }
    # 覆盖pyd哈希，替换原有py哈希
    build_data["step_hash"] = hash_dict
    with open(build_info_path, "w", encoding="utf-8") as f:
        json.dump(build_data, f, indent=2, ensure_ascii=False)
    print(f"\n✅ PYD哈希已自动写入：{build_info_path}")


# ===================== 命令行分支 =====================
# py -3.11 setup.py hash write
if len(sys.argv) >= 2 and sys.argv[1] == "hash":
    hash_result = generate_pyd_hash_dict()
    json_out = json.dumps(hash_result, indent=2)
    print("\n生成的step_hash内容：")
    print(json_out)
    # 自动写入参数
    if len(sys.argv) >= 3 and sys.argv[2] == "write":
        auto_write_buildinfo(hash_result)
    sys.exit(0)

# ===================== Cython编译分支 =====================
# py -3.11 setup.py build_ext --inplace
print(f"工作目录：{current_dir}")
print("待编译源码列表：", target_py)
for f in target_py:
    if not os.path.exists(f):
        print(f"警告：源码缺失 {f}")

setup(
    name="StepCalibModules",
    ext_modules=cythonize(
        target_py,
        compiler_directives={"language_level": "3"}
    )
)