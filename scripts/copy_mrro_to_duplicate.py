#!/usr/bin/env python3
"""
Copy downloaded CMIP6 runoff files to duplicate subfolder
"""

import os
import shutil
from pathlib import Path

# Paths
SOURCE_DIR = '../data/cmip6_mrro'
DEST_DIR = 'data/cmip6_mrro'

def main():
    print("=" * 60)
    print("Copying CMIP6 runoff files to duplicate subfolder")
    print("=" * 60)
    print(f"Source: {SOURCE_DIR}")
    print(f"Destination: {DEST_DIR}")
    print()
    
    # Check if source exists
    if not os.path.exists(SOURCE_DIR):
        print(f"✗ Source directory does not exist: {SOURCE_DIR}")
        return
    
    # Create destination directory
    os.makedirs(DEST_DIR, exist_ok=True)
    print(f"✓ Created destination directory: {DEST_DIR}")
    print()
    
    # Copy all model directories
    copied_count = 0
    total_files = 0
    total_size = 0
    
    model_dirs = sorted([d for d in os.listdir(SOURCE_DIR) if os.path.isdir(os.path.join(SOURCE_DIR, d))])
    
    for i, model_dir in enumerate(model_dirs, 1):
        src_path = os.path.join(SOURCE_DIR, model_dir)
        dst_path = os.path.join(DEST_DIR, model_dir)
        
        print(f"[{i}/{len(model_dirs)}] Copying {model_dir}...")
        
        try:
            # Count files in source
            files_in_src = len([f for f in os.listdir(src_path) if f.endswith('.nc')])
            
            # Remove destination if it exists
            if os.path.exists(dst_path):
                shutil.rmtree(dst_path)
            
            # Copy directory
            shutil.copytree(src_path, dst_path)
            
            # Count files in destination
            files_in_dst = len([f for f in os.listdir(dst_path) if f.endswith('.nc')])
            
            # Calculate size
            dir_size = sum(os.path.getsize(os.path.join(dst_path, f)) 
                          for f in os.listdir(dst_path) if f.endswith('.nc'))
            
            copied_count += 1
            total_files += files_in_dst
            total_size += dir_size
            
            print(f"  ✓ Copied {files_in_dst} file(s) ({dir_size / 1e6:.1f} MB)")
            
        except Exception as e:
            print(f"  ✗ Error copying {model_dir}: {e}")
    
    # Summary
    print("\n" + "=" * 60)
    print("COPY SUMMARY")
    print("=" * 60)
    print(f"Model directories copied: {copied_count}/{len(model_dirs)}")
    print(f"Total files copied: {total_files}")
    print(f"Total size: {total_size / 1e9:.2f} GB")
    print(f"\nFiles copied to: {os.path.abspath(DEST_DIR)}")
    print("=" * 60)

if __name__ == '__main__':
    main()










