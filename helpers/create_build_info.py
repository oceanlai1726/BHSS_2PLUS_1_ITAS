# -*- coding: utf-8 -*-
"""
Created on Tue Jul 14 13:42:06 2026
@author: iliyas
"""

import json
import subprocess
import datetime
import sys
import re
import os
import importlib.metadata

def get_actual_script_dependencies(script_folder="."):
    imported_libs = set()
    
    # 1. Regex to find 'import library' or 'from library import ...'
    import_regex = re.compile(r'^(?:import|from)\s+([a-zA-Z0-9_]+)')
    
    # 2. Look through all python files in your folder
    for file in os.listdir(script_folder):
        if file.endswith('.py') and file != 'generate_build_info.py':
            with open(os.path.join(script_folder, file), 'r', encoding='utf-8') as f:
                for line in f:
                    match = import_regex.match(line.strip())
                    if match:
                        imported_libs.add(match.group(1))
                        
    # 3. Filter out standard built-in libraries (like os, sys, json) and get versions
    dependencies = {}
    for lib in imported_libs:
        try:
            # Only external libraries will have a metadata version
            dependencies[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            # Skip built-ins (math, os, sys) or local script imports
            continue
            
    return dependencies

def get_git_revision_hash():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
    except Exception:
        return "unknown"

def get_git_branch():
    try:
        return subprocess.check_output(['git', 'rev-parse', '--abbrev-ref', 'HEAD']).decode('ascii').strip()
    except Exception:
        return "unknown"

def main():
    build_info = {
        "project_name": "BHSS_iTAS_2plus1",
        "CI_number": "45892",
        "build_version": "1.0.0",  # Bump this manually or pull from a VERSION file
        "build_timestamp": datetime.datetime.utcnow().strftime('%b %d, %Y at %H:%M'),
        "git_commit": get_git_revision_hash(),
        "git_branch": get_git_branch(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "dependencies": get_actual_script_dependencies()
    }

    with open('build-info.json', 'w') as f:
        json.dump(build_info, f, indent=2)
    print("✓ build-info.json successfully generated!")


if __name__ == "__main__":
    main()