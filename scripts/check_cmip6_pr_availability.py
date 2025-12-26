#!/usr/bin/env python3
"""
Check CMIP6 SSP3-7.0 precipitation data availability (no download)
"""

import requests
import json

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

def check_model_availability(model_name):
    """Check if SSP3-7.0 precipitation data is available for a model"""
    base_url = 'https://esgf-node.llnl.gov/esg-search/search'
    
    params = {
        'project': 'CMIP6',
        'experiment_id': 'ssp370',
        'variable_id': 'pr',
        'frequency': 'mon',
        'source_id': model_name,
        'format': 'application/solr+json',
        'limit': 5,
        'fields': 'title,size,variant_label'
    }
    
    try:
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        num_found = data['response']['numFound']
        
        if num_found > 0:
            files = data['response']['docs']
            # Get variant info
            variants = set()
            total_size = 0
            for file in files:
                if 'variant_label' in file:
                    variant = file['variant_label'][0] if isinstance(file['variant_label'], list) else file['variant_label']
                    variants.add(variant)
                if 'size' in file:
                    size = file['size'][0] if isinstance(file['size'], list) else file['size']
                    total_size += size
            
            return {
                'available': True,
                'num_files': num_found,
                'variants': list(variants),
                'approx_size_gb': total_size / 1e9
            }
        else:
            return {
                'available': False,
                'num_files': 0,
                'variants': [],
                'approx_size_gb': 0
            }
            
    except Exception as e:
        return {
            'available': False,
            'error': str(e),
            'num_files': 0,
            'variants': [],
            'approx_size_gb': 0
        }

def main():
    print("=== CMIP6 SSP3-7.0 Precipitation Data Availability Check ===")
    print("Variable: pr (precipitation)")
    print("Experiment: ssp370")
    print("Frequency: monthly")
    print()
    
    available_models = []
    unavailable_models = []
    error_models = []
    total_size = 0
    
    for i, model in enumerate(CMIP6_MODELS, 1):
        print(f"[{i}/{len(CMIP6_MODELS)}] Checking {model}...", end=" ")
        
        result = check_model_availability(model)
        
        if 'error' in result:
            print(f"ERROR: {result['error']}")
            error_models.append(model)
        elif result['available']:
            print(f"✓ Available - {result['num_files']} files, {result['approx_size_gb']:.2f} GB")
            if result['variants']:
                print(f"    Variants: {', '.join(result['variants'])}")
            available_models.append(model)
            total_size += result['approx_size_gb']
        else:
            print("✗ Not available")
            unavailable_models.append(model)
    
    print()
    print("=== Summary ===")
    print(f"Available: {len(available_models)}/{len(CMIP6_MODELS)} models")
    print(f"Estimated total download size: {total_size:.2f} GB")
    
    if available_models:
        print(f"\nAvailable models:")
        for model in available_models:
            print(f"  ✓ {model}")
    
    if unavailable_models:
        print(f"\nUnavailable models:")
        for model in unavailable_models:
            print(f"  ✗ {model}")
    
    if error_models:
        print(f"\nModels with errors:")
        for model in error_models:
            print(f"  ? {model}")
    
    print(f"\nNote: This is just a data availability check.")
    print(f"To actually download the data, run: python download_cmip6_pr_ssp370.py")

if __name__ == '__main__':
    main() 