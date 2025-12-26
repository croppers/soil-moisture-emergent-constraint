#!/usr/bin/env python3
"""
Download CMIP6 SSP3-7.0 runoff data for all models
"""

import os
import requests
import subprocess
import json
from pathlib import Path

# Configuration
OUTPUT_DIR = '../data/cmip6_mrro_ssp370'
BASE_URL = 'https://esgf-node.llnl.gov/esg-search/search'

# CMIP6 models from our analysis
CMIP6_MODELS = [
    'ACCESS-CM2',
    'BCC-CSM2-MR', 
    'CESM2',
    'CMCC-CM2-SR5',
    'CMCC-ESM2',
    'CNRM-CM6-1',
    'CNRM-ESM2-1',
    'CanESM5',
    'CanESM5-1',
    'EC-Earth3',
    'EC-Earth3-Veg',
    'FGOALS-g3',
    'GFDL-ESM4',
    'GISS-E2-1-G',
    'IPSL-CM6A-LR',
    'KACE-1-0-G',
    'MIROC6',
    'MPI-ESM1-2-HR',
    'MPI-ESM1-2-LR',
    'MRI-ESM2-0',
    'NorESM2-LM',
    'NorESM2-MM',
    'TaiESM1',
    'UKESM1-0-LL'
]

def search_cmip6_files(model_name, time_range='2015-2100'):
    """
    Search for CMIP6 files using ESGF search API
    """
    print(f"Searching for {model_name} runoff data...")
    
    params = {
        'project': 'CMIP6',
        'experiment_id': 'ssp370',
        'variable_id': 'mrro',
        'frequency': 'mon',
        'source_id': model_name,
        'format': 'application/solr+json',
        'limit': 1000,
        'fields': 'download_url,title,size,variant_label'
    }
    
    try:
        response = requests.get(BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        
        if data['response']['numFound'] == 0:
            print(f"  No files found for {model_name}")
            return []
        
        files = data['response']['docs']
        print(f"  Found {len(files)} files for {model_name}")
        
        # Filter for the first available variant/member and get all its files
        if files:
            file_info = []
            # Get the first variant available
            first_variant = None
            for file in files:
                if 'variant_label' in file:
                    variant = file['variant_label'][0] if isinstance(file['variant_label'], list) else file['variant_label']
                    if first_variant is None:
                        first_variant = variant
                    
                    # Only include files from the first variant
                    if variant == first_variant and 'download_url' in file:
                        urls = file['download_url']
                        if isinstance(urls, list) and len(urls) > 0:
                            # Get HTTPServer URL (usually the first one that contains httpserver)
                            http_url = None
                            for url in urls:
                                if 'httpserver' in url.lower() or '.nc|' in url:
                                    http_url = url.split('|')[0]  # Remove the checksum part
                                    break
                            
                            if http_url:
                                file_info.append({
                                    'url': http_url,
                                    'title': file.get('title', ['Unknown'])[0] if isinstance(file.get('title'), list) else file.get('title', 'Unknown'),
                                    'size': file.get('size', [0])[0] if isinstance(file.get('size'), list) else file.get('size', 0),
                                    'variant': variant
                                })
            
            if file_info:
                print(f"  Selected variant: {first_variant} ({len(file_info)} files)")
            
            return file_info  # Return all files to get complete time series
        
    except Exception as e:
        print(f"  Error searching for {model_name}: {e}")
        return []

def download_file(file_info, output_dir, model_name):
    """
    Download a single file using wget
    """
    url = file_info['url']
    title = file_info['title']
    size = file_info['size']
    
    # Extract filename from URL or title
    if '.nc' in url:
        filename = url.split('/')[-1]
    else:
        filename = f"{title}.nc" if not title.endswith('.nc') else title
    
    # Create model subdirectory
    model_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    output_path = os.path.join(model_dir, filename)
    
    # Check if file already exists
    if os.path.exists(output_path):
        print(f"    File already exists: {filename}")
        return True
    
    print(f"    Downloading: {filename} ({size/1e9:.2f} GB)")
    
    try:
        # Use wget to download
        cmd = ['wget', '-O', output_path, url]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)  # 1 hour timeout
        
        if result.returncode == 0:
            print(f"    ✓ Downloaded: {filename}")
            return True
        else:
            print(f"    ✗ Failed to download {filename}: {result.stderr}")
            # Clean up partial file
            if os.path.exists(output_path):
                os.remove(output_path)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"    ✗ Timeout downloading {filename}")
        if os.path.exists(output_path):
            os.remove(output_path)
        return False
    except Exception as e:
        print(f"    ✗ Error downloading {filename}: {e}")
        if os.path.exists(output_path):
            os.remove(output_path)
        return False

def main():
    print("=== CMIP6 SSP3-7.0 Runoff Download ===")
    print(f"Target: {len(CMIP6_MODELS)} models")
    print(f"Variable: mrro (runoff)")
    print(f"Experiment: ssp370")
    print(f"Frequency: monthly")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Note: Downloads ALL files per model to get complete 2015-2100 time series")
    print()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Download summary
    successful_models = []
    failed_models = []
    no_data_found = []
    total_files_downloaded = 0
    
    for i, model in enumerate(CMIP6_MODELS, 1):
        print(f"[{i}/{len(CMIP6_MODELS)}] Processing {model}...")
        
        # Search for files
        files = search_cmip6_files(model)
        
        if not files:
            no_data_found.append(model)
            continue
        
        # Download all files for this model
        model_success = True
        files_downloaded = 0
        for j, file_info in enumerate(files, 1):
            print(f"  [{j}/{len(files)}]", end=" ")
            success = download_file(file_info, OUTPUT_DIR, model)
            if success:
                files_downloaded += 1
            else:
                model_success = False
        
        if model_success and files_downloaded > 0:
            successful_models.append(model)
            total_files_downloaded += files_downloaded
            print(f"  ✓ {model}: {files_downloaded}/{len(files)} files downloaded")
        else:
            failed_models.append(model)
            print(f"  ✗ {model}: Download failed or incomplete")
        
        print()  # Blank line between models
    
    # Summary
    print("=== Download Summary ===")
    print(f"Successful models: {len(successful_models)}/{len(CMIP6_MODELS)}")
    print(f"Total files downloaded: {total_files_downloaded}")
    
    if successful_models:
        print(f"\nSuccessful downloads:")
        for model in successful_models:
            print(f"  ✓ {model}")
    
    if failed_models:
        print(f"\nFailed downloads:")
        for model in failed_models:
            print(f"  ✗ {model}")
    
    if no_data_found:
        print(f"\nNo data found:")
        for model in no_data_found:
            print(f"  ? {model}")
    
    print(f"\nFiles saved to: {OUTPUT_DIR}")
    print("Each model has its own subdirectory with all time series files.")

if __name__ == '__main__':
    # First, let's just search and see what's available without downloading
    print("Starting CMIP6 runoff data search and download...")
    print("\nThis will download ALL files for each model to get the complete SSP3-7.0 time series (2015-2100)")
    print("WARNING: This will download large files (potentially several GB each)")
    print("Make sure you have sufficient disk space and network bandwidth.")
    
    response = input("\nDo you want to proceed? (y/N): ")
    if response.lower() in ['y', 'yes']:
        main()
    else:
        print("Download cancelled.") 