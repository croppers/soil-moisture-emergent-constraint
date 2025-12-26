#!/usr/bin/env python3
"""
Check which models don't have evaporation data available.
"""

import sys
import xarray as xr

sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change

def get_all_models():
    """Get list of all available models from SM data."""
    models = set()
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    hist_models = {str(m).upper(): m for m in ds_hist.model.values}
                    fut_models = {str(m).upper(): m for m in ds_fut.model.values}
                    models = set(hist_models.keys()) & set(fut_models.keys())
    except Exception as e:
        print(f"Error loading model list: {e}")
    return sorted(list(models))

def main():
    print("=== Checking Evaporation Data Availability ===\n")
    
    # Get all models from SM dataset
    all_models = get_all_models()
    print(f"Total models in SM dataset: {len(all_models)}\n")
    
    # Check which models have evaporation data
    models_with_evap = []
    models_without_evap = []
    
    print("Checking evaporation data availability...\n")
    
    for model in all_models:
        evap_changes = get_seasonal_evaporation_change(model)
        if evap_changes and 'Annual' in evap_changes:
            models_with_evap.append(model)
        else:
            models_without_evap.append(model)
    
    print(f"Models WITH evaporation data: {len(models_with_evap)}")
    print(f"  {models_with_evap}\n")
    
    print(f"Models WITHOUT evaporation data: {len(models_without_evap)}")
    if models_without_evap:
        print(f"  {models_without_evap}\n")
    else:
        print("  None\n")
    
    # Also check what the actual model names are (not just uppercase)
    print("=== Detailed Check ===\n")
    print("Models missing evaporation data:")
    for model_upper in models_without_evap:
        print(f"  - {model_upper}")
        # Try to see if there are any files that might match
        import os
        from pathlib import Path
        evap_dir = Path('data/cmip6_evap')
        if evap_dir.exists():
            matching_files = list(evap_dir.rglob(f'*{model_upper}*.nc'))
            if matching_files:
                print(f"    (Found {len(matching_files)} potential files but data extraction failed)")
            else:
                print(f"    (No matching files found in data/cmip6_evap/)")
    
    print("\n=== Summary ===")
    print(f"Total models: {len(all_models)}")
    print(f"With evaporation: {len(models_with_evap)} ({100*len(models_with_evap)/len(all_models):.1f}%)")
    print(f"Without evaporation: {len(models_without_evap)} ({100*len(models_without_evap)/len(all_models):.1f}%)")

if __name__ == '__main__':
    main()








