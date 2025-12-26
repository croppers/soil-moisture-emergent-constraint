#!/usr/bin/env python3
"""
Download evaporation data for missing models using ESGF wget script approach.
Models: CanESM5-1, KACE-1-0-G, UKESM1-0-LL
"""

import os
import requests
import subprocess
import time
from pathlib import Path

# Missing models
MISSING_MODELS = {
    'CanESM5-1': 'r1i1p1f1',  # Use first available variant
    'KACE-1-0-G': 'r1i1p1f1',
    'UKESM1-0-LL': 'r1i1p1f2'
}

ESGF_WGET_URL = 'https://esgf-node.llnl.gov/esg-search/wget'
OUTPUT_DIR = 'data/cmip6_evap'

def get_wget_script(model_name, experiment, variant_label=None):
    """Get wget script from ESGF for downloading files."""
    params = {
        'project': 'CMIP6',
        'experiment_id': experiment,
        'variable_id': 'evspsbl',
        'frequency': 'mon',
        'table_id': 'Amon',
        'source_id': model_name,
        'format': 'application/solr+json',
        'limit': 100
    }
    
    if variant_label:
        params['variant_label'] = variant_label
    
    try:
        response = requests.get(ESGF_WGET_URL, params=params, timeout=30)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"    Error getting wget script: {e}")
        return None

def extract_download_urls(wget_script):
    """Extract download URLs from wget script."""
    if not wget_script:
        return []
    
    urls = []
    lines = wget_script.split('\n')
    
    for line in lines:
        # Look for lines with http URLs and .nc files
        if 'http' in line and '.nc' in line:
            # Extract URL (usually at the end of the line or in quotes)
            parts = line.split()
            for part in parts:
                if part.startswith('http') and '.nc' in part:
                    # Clean up URL (remove quotes, etc.)
                    url = part.strip('"\'')
                    if url not in urls:
                        urls.append(url)
    
    return urls

def download_with_wget(url, output_path):
    """Download a file using wget."""
    try:
        cmd = ['wget', '--no-check-certificate', '-O', str(output_path), url]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        
        if result.returncode == 0:
            return True
        else:
            print(f"      Error: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print(f"      Timeout downloading")
        return False
    except FileNotFoundError:
        print(f"      wget not found. Please install wget or use manual download.")
        return False
    except Exception as e:
        print(f"      Error: {e}")
        return False

def download_with_requests(url, output_path):
    """Download a file using requests (may require authentication)."""
    try:
        response = requests.get(url, stream=True, timeout=3600)
        response.raise_for_status()
        
        with open(output_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        
        return True
    except Exception as e:
        print(f"      Error: {e}")
        return False

def main():
    print("=" * 80)
    print("Downloading Missing Evaporation Data from ESGF")
    print("=" * 80)
    print(f"\nModels: {', '.join(MISSING_MODELS.keys())}")
    print(f"Variable: evspsbl (evaporation)")
    print(f"Experiments: historical, ssp370")
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Check if wget is available
    wget_available = subprocess.run(['which', 'wget'], capture_output=True).returncode == 0
    if wget_available:
        print("✓ wget is available - will use wget for downloads")
    else:
        print("⚠ wget not found - will try requests (may require authentication)")
    print()
    
    results = {}
    
    for model_name, default_variant in MISSING_MODELS.items():
        print(f"[{len(results)+1}/{len(MISSING_MODELS)}] Processing {model_name}...")
        results[model_name] = {}
        
        for experiment in ['historical', 'ssp370']:
            print(f"  {experiment}...")
            
            # Get wget script
            wget_script = get_wget_script(model_name, experiment, default_variant)
            
            if not wget_script:
                print(f"    ✗ Failed to get wget script")
                results[model_name][experiment] = {'status': 'failed', 'files': []}
                continue
            
            # Extract URLs
            urls = extract_download_urls(wget_script)
            
            if not urls:
                print(f"    ✗ No download URLs found in wget script")
                results[model_name][experiment] = {'status': 'no_urls', 'files': []}
                continue
            
            print(f"    ✓ Found {len(urls)} file(s) to download")
            
            # Create model directory
            model_dir = Path(OUTPUT_DIR) / model_name
            model_dir.mkdir(exist_ok=True)
            
            # Download files
            downloaded_files = []
            failed_files = []
            
            for i, url in enumerate(urls, 1):
                # Extract filename from URL
                filename = url.split('/')[-1].split('?')[0]  # Remove query parameters
                output_path = model_dir / filename
                
                # Check if already exists
                if output_path.exists():
                    print(f"    [{i}/{len(urls)}] File already exists: {filename}")
                    downloaded_files.append(str(output_path))
                    continue
                
                print(f"    [{i}/{len(urls)}] Downloading: {filename}...")
                
                # Try wget first, then requests
                success = False
                if wget_available:
                    success = download_with_wget(url, output_path)
                
                if not success:
                    print(f"      Trying requests...")
                    success = download_with_requests(url, output_path)
                
                if success and output_path.exists():
                    file_size = output_path.stat().st_size / (1024**2)  # MB
                    print(f"      ✓ Downloaded ({file_size:.1f} MB)")
                    downloaded_files.append(str(output_path))
                else:
                    print(f"      ✗ Failed to download")
                    failed_files.append(url)
            
            results[model_name][experiment] = {
                'status': 'success' if downloaded_files else 'failed',
                'files': downloaded_files,
                'failed': failed_files
            }
            
            if downloaded_files:
                print(f"    ✓ {len(downloaded_files)}/{len(urls)} files downloaded")
            else:
                print(f"    ✗ No files downloaded")
            
            time.sleep(1)  # Be nice to the server
        
        print()
    
    # Summary
    print("=" * 80)
    print("DOWNLOAD SUMMARY")
    print("=" * 80)
    
    for model_name, model_results in results.items():
        print(f"\n{model_name}:")
        for experiment in ['historical', 'ssp370']:
            if experiment in model_results:
                result = model_results[experiment]
                status = result['status']
                files = result['files']
                failed = result.get('failed', [])
                
                if status == 'success':
                    print(f"  {experiment}: ✓ {len(files)} file(s) downloaded")
                elif status == 'failed':
                    print(f"  {experiment}: ✗ Failed ({len(failed)} failed)")
                else:
                    print(f"  {experiment}: ✗ {status}")
    
    # Instructions for manual download if needed
    print("\n" + "=" * 80)
    print("MANUAL DOWNLOAD INSTRUCTIONS (if automated download failed)")
    print("=" * 80)
    print("\nIf automated download failed, you can:")
    print("\n1. Use ESGF Web Interface:")
    print("   - Go to: https://esgf-node.llnl.gov/search/cmip6/")
    print("   - Search for each model with:")
    print("     * variable_id=evspsbl")
    print("     * source_id=<model_name>")
    print("     * experiment_id=historical or ssp370")
    print("   - Select datasets and download")
    print("\n2. Use ESGF wget script manually:")
    print("   - Go to: https://esgf-node.llnl.gov/esg-search/wget")
    print("   - Use the same search parameters as above")
    print("   - Download the generated wget script")
    print("   - Run: bash <wget_script>")
    print("\n3. Direct file access (if you have ESGF credentials):")
    print("   - Some ESGF nodes require registration")
    print("   - Register at: https://esgf-node.llnl.gov/")
    print("   - Then use wget with your credentials")

if __name__ == '__main__':
    main()








