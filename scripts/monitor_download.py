#!/usr/bin/env python3
"""
Monitor CMIP6 download progress
"""

import os
import glob
from pathlib import Path

def check_download_progress():
    base_dir = '../data/cmip6_pr_ssp370'
    
    if not os.path.exists(base_dir):
        print("❌ Download directory not found")
        return
    
    # List all model directories
    model_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    print(f"📁 Found {len(model_dirs)} model directories")
    
    completed_files = []
    in_progress = []
    empty_dirs = []
    
    total_size = 0
    
    for model_dir in sorted(model_dirs):
        model_path = os.path.join(base_dir, model_dir)
        files = glob.glob(os.path.join(model_path, "*.nc"))
        
        if files:
            file_path = files[0]
            file_size = os.path.getsize(file_path)
            size_mb = file_size / 1024 / 1024
            total_size += file_size
            
            if size_mb > 10:  # Assume complete if > 10MB
                completed_files.append((model_dir, size_mb))
            else:
                in_progress.append((model_dir, size_mb))
        else:
            empty_dirs.append(model_dir)
    
    print(f"\n✅ Completed downloads: {len(completed_files)}")
    for model, size in completed_files:
        print(f"   {model}: {size:.1f} MB")
    
    if in_progress:
        print(f"\n🔄 In progress: {len(in_progress)}")
        for model, size in in_progress:
            print(f"   {model}: {size:.1f} MB")
    
    if empty_dirs:
        print(f"\n⏳ Pending: {len(empty_dirs)}")
        for model in empty_dirs:
            print(f"   {model}")
    
    print(f"\n📊 Total downloaded: {total_size / 1024 / 1024 / 1024:.2f} GB")
    
    # Expected models
    expected_models = [
        'ACCESS-CM2', 'BCC-CSM2-MR', 'CESM2', 'CMCC-CM2-SR5', 'CMCC-ESM2', 
        'CNRM-CM6-1', 'CNRM-ESM2-1', 'CanESM5', 'EC-Earth3', 'EC-Earth3-Veg', 
        'FGOALS-g3', 'GFDL-ESM4', 'GISS-E2-1-G', 'IPSL-CM6A-LR', 'KACE-1-0-G', 
        'MIROC6', 'MPI-ESM1-2-HR', 'MPI-ESM1-2-LR', 'MRI-ESM2-0', 'NorESM2-LM', 
        'NorESM2-MM', 'TaiESM1', 'UKESM1-0-LL'
    ]
    
    progress_pct = (len(completed_files) / len(expected_models)) * 100
    print(f"📈 Overall progress: {len(completed_files)}/{len(expected_models)} ({progress_pct:.1f}%)")

if __name__ == '__main__':
    print("=== CMIP6 Download Progress Monitor ===")
    check_download_progress() 