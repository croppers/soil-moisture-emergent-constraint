#!/usr/bin/env python3
"""
Download CMIP6 historical and SSP3-7.0 evaporation data using Pangeo Google Cloud catalog
"""

import os
import pandas as pd
import xarray as xr
import intake
import requests
from pathlib import Path

# Configuration
OUTPUT_DIR = 'data/cmip6_evap'
PANGEO_CATALOG_URL = 'https://storage.googleapis.com/cmip6/pangeo-cmip6.json'
BASE_URL = 'https://esgf-node.llnl.gov/esg-search/search'

# Experiments to download
EXPERIMENTS = {
    'historical': {
        'activity_id': 'CMIP',
        'time_slice': ('1850-01-01', '2014-12-31'),
        'description': 'Historical (1850-2014)'
    },
    'ssp370': {
        'activity_id': 'ScenarioMIP',
        'time_slice': ('2015-01-01', '2100-12-31'),
        'description': 'SSP3-7.0 (2015-2100)'
    }
}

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

def load_pangeo_catalog():
    """Load the Pangeo CMIP6 catalog"""
    print("Loading Pangeo CMIP6 catalog...")
    try:
        cat = intake.open_esm_datastore(PANGEO_CATALOG_URL)
        print(f"✓ Catalog loaded with {len(cat.df)} entries")
        return cat
    except Exception as e:
        print(f"✗ Error loading catalog: {e}")
        return None

def find_model_data(catalog, model_name, experiment_id):
    """Find evaporation data for a specific model and experiment"""
    
    exp_config = EXPERIMENTS[experiment_id]
    
    # Search criteria - evspsbl is in Amon table (Atmosphere monthly)
    query = {
        'activity_id': exp_config['activity_id'],
        'experiment_id': experiment_id,
        'table_id': 'Amon',
        'variable_id': 'evspsbl',
        'source_id': model_name
    }
    
    print(f"  Searching for {model_name} ({experiment_id})...")
    
    try:
        # Search the catalog
        subset = catalog.search(**query)
        
        if len(subset.df) == 0:
            print(f"    ✗ No data found for {model_name} ({experiment_id})")
            return None
        
        # Get the first available variant (usually r1i1p1f1)
        available_variants = subset.df['member_id'].unique()
        first_variant = sorted(available_variants)[0]
        
        # Filter to just this variant
        variant_subset = subset.search(member_id=first_variant)
        
        print(f"    ✓ Found data for {model_name} ({experiment_id}, variant: {first_variant})")
        print(f"      {len(variant_subset.df)} datasets available")
        
        return variant_subset
        
    except Exception as e:
        print(f"    ✗ Error searching for {model_name} ({experiment_id}): {e}")
        return None

def download_model_data(subset, model_name, experiment_id, output_dir):
    """Download and save model data as NetCDF"""
    
    exp_config = EXPERIMENTS[experiment_id]
    time_start, time_end = exp_config['time_slice']
    
    model_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_dir, exist_ok=True)
    
    # Create filename based on experiment
    if experiment_id == 'historical':
        time_str = '1850-2014'
    else:
        time_str = '2015-2100'
    
    output_file = os.path.join(model_dir, f'evspsbl_Amon_{model_name}_{experiment_id}_monthly_{time_str}.nc')
    
    # Check if file already exists
    if os.path.exists(output_file):
        print(f"    File already exists: {os.path.basename(output_file)}")
        return True
    
    try:
        print(f"    Loading data from cloud...")
        
        # Load the datasets
        datasets = subset.to_dataset_dict()
        
        if not datasets:
            print(f"    ✗ No datasets found for {model_name} ({experiment_id})")
            return False
        
        # Combine all datasets (if multiple)
        combined_datasets = []
        for key, ds in datasets.items():
            print(f"      Loading dataset: {key}")
            # Load the evaporation data
            evap_data = ds['evspsbl']
            combined_datasets.append(evap_data)
        
        # Concatenate along time dimension if multiple datasets
        if len(combined_datasets) > 1:
            print(f"      Combining {len(combined_datasets)} datasets...")
            combined_data = xr.concat(combined_datasets, dim='time')
        else:
            combined_data = combined_datasets[0]
        
        # Sort by time to ensure proper ordering
        combined_data = combined_data.sortby('time')
        
        # Filter to appropriate time period
        # Handle different calendar types (some models use 360-day calendars)
        try:
            time_slice = combined_data.sel(time=slice(time_start, time_end))
        except (ValueError, TypeError) as e:
            # If date slicing fails (e.g., 360-day calendar), use year-based filtering
            print(f"      Note: Using year-based filtering due to calendar type")
            if experiment_id == 'historical':
                time_slice = combined_data.sel(time=(combined_data['time.year'] >= 1980) & (combined_data['time.year'] <= 2014))
            else:  # ssp370
                time_slice = combined_data.sel(time=(combined_data['time.year'] >= 2070) & (combined_data['time.year'] <= 2099))
        
        print(f"      Time range: {time_slice.time.min().values} to {time_slice.time.max().values}")
        print(f"      Shape: {time_slice.shape}")
        print(f"      Size: {time_slice.nbytes / 1e9:.2f} GB")
        
        # Convert to dataset for saving
        output_ds = time_slice.to_dataset(name='evspsbl')
        
        # Add metadata
        output_ds.attrs['title'] = f'CMIP6 {model_name} {experiment_id} evaporation'
        output_ds.attrs['source'] = 'Pangeo CMIP6 Google Cloud'
        output_ds.attrs['experiment'] = experiment_id
        output_ds.attrs['frequency'] = 'monthly'
        
        print(f"      Saving to: {os.path.basename(output_file)}")
        
        # Save as NetCDF
        output_ds.to_netcdf(output_file)
        
        print(f"    ✓ Successfully saved {model_name} {experiment_id} data")
        return True
        
    except Exception as e:
        print(f"    ✗ Error downloading {model_name} ({experiment_id}): {e}")
        import traceback
        traceback.print_exc()
        # Clean up partial file
        if os.path.exists(output_file):
            os.remove(output_file)
        return False

def check_availability():
    """Check availability of evaporation data for all models and experiments"""
    print("=== Checking Availability ===")
    print(f"Checking {len(CMIP6_MODELS)} models for evaporation data...")
    print(f"Experiments: {', '.join(EXPERIMENTS.keys())}")
    print()
    
    # Check Pangeo availability
    print("Checking Pangeo CMIP6 Google Cloud catalog...")
    catalog = load_pangeo_catalog()
    if catalog is None:
        print("✗ Failed to load Pangeo catalog")
        pangeo_available = {}
        return None, pangeo_available, {}
    
    pangeo_available = {}
    
    for exp_id, exp_config in EXPERIMENTS.items():
        print(f"\n  Checking {exp_id}...")
        exp_subset = catalog.search(
            activity_id=exp_config['activity_id'],
            experiment_id=exp_id,
            table_id='Amon',
            variable_id='evspsbl'
        )
        available_models = sorted(exp_subset.df['source_id'].unique())
        pangeo_available[exp_id] = available_models
        print(f"    ✓ {exp_id}: {len(available_models)}/{len(CMIP6_MODELS)} models available")
    
    # Check ESGF availability
    print("\nChecking ESGF...")
    esgf_available = {}
    
    for exp_id, exp_config in EXPERIMENTS.items():
        print(f"  Checking {exp_id}...")
        exp_models = []
        for model in CMIP6_MODELS:
            params = {
                'project': 'CMIP6',
                'experiment_id': exp_id,
                'variable_id': 'evspsbl',
                'frequency': 'mon',
                'source_id': model,
                'format': 'application/solr+json',
                'limit': 1
            }
            try:
                response = requests.get(BASE_URL, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()
                if data['response']['numFound'] > 0:
                    exp_models.append(model)
            except:
                pass
        esgf_available[exp_id] = exp_models
        print(f"    ✓ {exp_id}: {len(exp_models)}/{len(CMIP6_MODELS)} models available")
    
    # Summary
    print("\n" + "=" * 60)
    print("AVAILABILITY SUMMARY:")
    for exp_id in EXPERIMENTS.keys():
        pangeo_count = len(pangeo_available.get(exp_id, []))
        esgf_count = len(esgf_available.get(exp_id, []))
        print(f"  {exp_id}:")
        print(f"    Pangeo: {pangeo_count}/{len(CMIP6_MODELS)} models")
        print(f"    ESGF:   {esgf_count}/{len(CMIP6_MODELS)} models")
    
    print("=" * 60)
    print()
    
    return catalog, pangeo_available, esgf_available

def main(catalog=None, pangeo_available=None):
    print("=== CMIP6 Historical and SSP3-7.0 Evaporation Download via Pangeo ===")
    print(f"Target: {len(CMIP6_MODELS)} models")
    print(f"Variable: evspsbl (evaporation)")
    print(f"Experiments: {', '.join(EXPERIMENTS.keys())}")
    print(f"Frequency: monthly")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Source: Pangeo CMIP6 Google Cloud")
    print()
    
    # Load catalog if not provided
    if catalog is None:
        catalog = load_pangeo_catalog()
        if catalog is None:
            print("Failed to load catalog. Exiting.")
            return
        
        # Get available models for each experiment
        pangeo_available = {}
        for exp_id, exp_config in EXPERIMENTS.items():
            exp_subset = catalog.search(
                activity_id=exp_config['activity_id'],
                experiment_id=exp_id,
                table_id='Amon',
                variable_id='evspsbl'
            )
            pangeo_available[exp_id] = sorted(exp_subset.df['source_id'].unique())
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Download data for each experiment
    all_successful = {}
    all_failed = {}
    all_missing = {}
    
    for exp_id, exp_config in EXPERIMENTS.items():
        print(f"\n{'='*60}")
        print(f"DOWNLOADING: {exp_id.upper()} ({exp_config['description']})")
        print(f"{'='*60}")
        
        available_models = pangeo_available.get(exp_id, [])
        
        if not available_models:
            print(f"No models available for {exp_id}. Skipping.")
            all_missing[exp_id] = CMIP6_MODELS.copy()
            continue
        
        successful_downloads = []
        failed_downloads = []
        missing_models = []
        
        for i, model in enumerate(CMIP6_MODELS, 1):
            print(f"\n[{i}/{len(CMIP6_MODELS)}] Processing {model} ({exp_id})...")
            
            if model not in available_models:
                print(f"  ✗ {model} not available in Pangeo catalog for {exp_id}")
                missing_models.append(model)
                continue
            
            # Find model data
            subset = find_model_data(catalog, model, exp_id)
            if subset is None:
                failed_downloads.append(model)
                continue
            
            # Download the data
            success = download_model_data(subset, model, exp_id, OUTPUT_DIR)
            
            if success:
                successful_downloads.append(model)
            else:
                failed_downloads.append(model)
        
        all_successful[exp_id] = successful_downloads
        all_failed[exp_id] = failed_downloads
        all_missing[exp_id] = missing_models
    
    # Summary
    print("\n" + "=" * 60)
    print("=== Download Summary ===")
    for exp_id in EXPERIMENTS.keys():
        successful = all_successful.get(exp_id, [])
        failed = all_failed.get(exp_id, [])
        missing = all_missing.get(exp_id, [])
        print(f"\n{exp_id.upper()}:")
        print(f"  Successful: {len(successful)}/{len(CMIP6_MODELS)}")
        print(f"  Failed: {len(failed)}")
        print(f"  Missing: {len(missing)}")
    
    print(f"\nFiles saved to: {OUTPUT_DIR}")
    print("Each model has separate files for historical and ssp370 experiments.")

if __name__ == '__main__':
    print("CMIP6 Pangeo Cloud Download - Evaporation")
    print("This will download CMIP6 historical and SSP3-7.0 evaporation data from Pangeo's Google Cloud catalog")
    print("No registration required - data is publicly accessible")
    print()
    
    # Check availability first
    catalog, pangeo_available, esgf_available = check_availability()
    
    if catalog is None:
        print("Failed to load catalog. Exiting.")
    elif not any(pangeo_available.values()):
        print("No models available in Pangeo for any experiment. Exiting.")
    else:
        print("\nStarting download...")
        main(catalog=catalog, pangeo_available=pangeo_available)



