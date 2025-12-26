#!/usr/bin/env python3
"""
Compute SSP3-7.0 precipitation trends for CMIP6 models
Calculates percentage change from historical to future periods
"""

import os
import sys
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
import traceback

# Configuration
CMIP6_DATA_DIR = '../data/cmip6_pr_ssp370'
OUTPUT_FILE = '../data/cmip6_precipitation_trends.csv'

# Regional bounds (same as soil moisture analysis)
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS = (245, 260)  # 0-360 convention

# Time periods
# NOTE: Must match soil moisture analysis periods for consistency!
# Historical period matches compute_metrics_utils.py: 1980-2014
# Future period matches compute_metrics_utils.py: 2070-2099
HIST_PERIOD = ('1980-01-01', '2014-12-31')  # Historical baseline (35 years) - matches soil moisture
FUT_PERIOD = ('2070-01-01', '2099-12-31')   # Future period (30 years) - matches soil moisture

# Debug flag
DEBUG = True

def calculate_regional_weighted_mean(data_array, lat_dim='lat', lon_dim='lon'):
    """Calculate cosine-latitude weighted spatial mean"""
    if DEBUG:
        print(f"    [DEBUG] calculate_regional_weighted_mean called")
        print(f"    [DEBUG]   Input shape: {data_array.shape}")
        print(f"    [DEBUG]   Input dims: {data_array.dims}")
        print(f"    [DEBUG]   Looking for lat_dim='{lat_dim}', lon_dim='{lon_dim}'")
    
    if lat_dim not in data_array.dims or lon_dim not in data_array.dims:
        raise ValueError(f"Data must have {lat_dim} and {lon_dim} dimensions")
    
    # Get latitude weights
    weights = np.cos(np.deg2rad(data_array[lat_dim]))
    weights_da = xr.DataArray(weights, coords={lat_dim: data_array[lat_dim]}, dims=[lat_dim])
    
    if DEBUG:
        print(f"    [DEBUG]   Latitude range: {float(data_array[lat_dim].min()):.2f} to {float(data_array[lat_dim].max()):.2f}")
        print(f"    [DEBUG]   Longitude range: {float(data_array[lon_dim].min()):.2f} to {float(data_array[lon_dim].max()):.2f}")
    
    # Apply weights and compute mean
    weighted_data = data_array.weighted(weights_da)
    regional_mean = weighted_data.mean(dim=(lat_dim, lon_dim), skipna=True)
    
    if DEBUG:
        print(f"    [DEBUG]   Output shape: {regional_mean.shape}")
        print(f"    [DEBUG]   Output dims: {regional_mean.dims}")
    
    return regional_mean

def process_model_data(model_path):
    """Process a single model's precipitation data"""
    model_name = os.path.basename(model_path)
    
    if DEBUG:
        print(f"  [DEBUG] Processing model: {model_name}")
        print(f"  [DEBUG]   Model path: {model_path}")
        print(f"  [DEBUG]   Path exists: {os.path.exists(model_path)}")
    
    # Find the NetCDF file
    nc_files = list(Path(model_path).glob('*.nc'))
    if DEBUG:
        print(f"  [DEBUG]   Found {len(nc_files)} NetCDF file(s)")
        if nc_files:
            print(f"  [DEBUG]   First file: {nc_files[0]}")
    
    if not nc_files:
        print(f"  ✗ No NetCDF files found for {model_name}")
        return None
    
    # Separate historical and ssp370 files
    hist_files = [f for f in nc_files if 'historical' in f.name]
    ssp370_files = [f for f in nc_files if 'ssp370' in f.name]
    
    if DEBUG:
        print(f"  [DEBUG]   Found {len(hist_files)} historical file(s)")
        print(f"  [DEBUG]   Found {len(ssp370_files)} ssp370 file(s)")
    
    # We need both historical and ssp370 files
    if not hist_files:
        print(f"  ✗ No historical files found for {model_name} (need 1980-2014)")
        return None
    if not ssp370_files:
        print(f"  ✗ No ssp370 files found for {model_name} (need 2070-2099)")
        return None
    
    # Use historical files for historical period, ssp370 for future period
    # We'll process both separately
    
    try:
        print(f"  Processing {model_name}...")
        
        # Process historical files
        hist_datasets = []
        for hist_file in sorted(hist_files):
            if DEBUG:
                print(f"  [DEBUG]   Loading historical file: {hist_file.name}")
            try:
                ds = xr.open_dataset(hist_file)
                if 'pr' in ds.data_vars:
                    hist_datasets.append(ds)
                else:
                    ds.close()
            except Exception as e:
                if DEBUG:
                    print(f"  [DEBUG]   Error loading {hist_file.name}: {e}")
                continue
        
        # Process ssp370 files
        fut_datasets = []
        for fut_file in sorted(ssp370_files):
            if DEBUG:
                print(f"  [DEBUG]   Loading ssp370 file: {fut_file.name}")
            try:
                ds = xr.open_dataset(fut_file)
                if 'pr' in ds.data_vars:
                    fut_datasets.append(ds)
                else:
                    ds.close()
            except Exception as e:
                if DEBUG:
                    print(f"  [DEBUG]   Error loading {fut_file.name}: {e}")
                continue
        
        if not hist_datasets:
            print(f"  ✗ No valid historical datasets for {model_name}")
            return None
        if not fut_datasets:
            print(f"  ✗ No valid ssp370 datasets for {model_name}")
            return None
        
        # Combine historical datasets
        if len(hist_datasets) > 1:
            hist_pr = xr.concat([ds['pr'] for ds in hist_datasets], dim='time')
            for ds in hist_datasets:
                ds.close()
        else:
            hist_pr = hist_datasets[0]['pr']
            hist_datasets[0].close()
        
        # Combine ssp370 datasets
        if len(fut_datasets) > 1:
            fut_pr = xr.concat([ds['pr'] for ds in fut_datasets], dim='time')
            for ds in fut_datasets:
                ds.close()
        else:
            fut_pr = fut_datasets[0]['pr']
            fut_datasets[0].close()
        
        # Process historical data
        pr_data = hist_pr  # hist_pr is already the 'pr' DataArray
        
        if DEBUG:
            print(f"  [DEBUG]   Historical pr_data shape: {pr_data.shape}")
            print(f"  [DEBUG]   Historical pr_data dims: {pr_data.dims}")
            print(f"  [DEBUG]   Historical pr_data units: {pr_data.attrs.get('units', 'unknown')}")
            if 'time' in pr_data.dims:
                time_vals = pr_data.time.values
                try:
                    time_str_start = str(time_vals[0])
                    time_str_end = str(time_vals[-1])
                    print(f"  [DEBUG]   Historical time range: {time_str_start} to {time_str_end}")
                except:
                    print(f"  [DEBUG]   Historical time range: {time_vals[0]} to {time_vals[-1]}")
        
        # Check coordinate names and fix if needed
        lat_coord = 'lat' if 'lat' in pr_data.coords else 'latitude'
        lon_coord = 'lon' if 'lon' in pr_data.coords else 'longitude'
        
        if DEBUG:
            print(f"  [DEBUG]   Using lat_coord='{lat_coord}', lon_coord='{lon_coord}'")
        
        # Handle longitude convention (convert to 0-360 if needed)
        if lon_coord in pr_data.coords:
            lon_vals = pr_data[lon_coord].values
            lon_min, lon_max = lon_vals.min(), lon_vals.max()
            if DEBUG:
                print(f"  [DEBUG]   Historical longitude range before conversion: {lon_min:.2f} to {lon_max:.2f}")
            
            if lon_min < 0:  # -180 to 180 convention
                print(f"    Converting historical longitude from -180:180 to 0:360")
                pr_data = pr_data.assign_coords({lon_coord: (pr_data[lon_coord] % 360)})
                pr_data = pr_data.sortby(pr_data[lon_coord])
                if DEBUG:
                    lon_vals_new = pr_data[lon_coord].values
                    print(f"  [DEBUG]   Historical longitude range after conversion: {lon_vals_new.min():.2f} to {lon_vals_new.max():.2f}")
        
        # Select regional domain
        if DEBUG:
            print(f"  [DEBUG]   Selecting historical region:")
            print(f"  [DEBUG]     Latitude: {REGION_LAT_BOUNDS[0]} to {REGION_LAT_BOUNDS[1]}")
            print(f"  [DEBUG]     Longitude: {REGION_LON_BOUNDS[0]} to {REGION_LON_BOUNDS[1]} (0-360 convention)")
        
        pr_regional = pr_data.sel(
            {lat_coord: slice(REGION_LAT_BOUNDS[0], REGION_LAT_BOUNDS[1]),
             lon_coord: slice(REGION_LON_BOUNDS[0], REGION_LON_BOUNDS[1])}
        )
        
        if DEBUG:
            print(f"  [DEBUG]   Historical regional data shape: {pr_regional.shape}")
            print(f"  [DEBUG]   Historical regional data has NaN: {pr_regional.isnull().any().item()}")
        
        # Calculate regional weighted mean time series
        pr_ts = calculate_regional_weighted_mean(pr_regional, lat_coord, lon_coord)
        
        if DEBUG:
            print(f"  [DEBUG]   Historical time series shape: {pr_ts.shape}")
            print(f"  [DEBUG]   Historical time series mean: {float(pr_ts.mean().item()):.6f} kg/m²/s")
        
        # Resample to annual means to reduce noise
        hist_annual = pr_ts.resample(time='Y').mean(skipna=True)
        
        if DEBUG:
            print(f"  [DEBUG]   Historical annual data shape: {hist_annual.shape}")
            try:
                hist_time_start = str(hist_annual.time.values[0])
                hist_time_end = str(hist_annual.time.values[-1])
                print(f"  [DEBUG]   Historical annual data time range: {hist_time_start} to {hist_time_end}")
            except:
                print(f"  [DEBUG]   Historical annual data time range: {hist_annual.time.values[0]} to {hist_annual.time.values[-1]}")
        
        # Process future data (ssp370)
        # Check coordinate names for future data
        lat_coord_fut = 'lat' if 'lat' in fut_pr.coords else 'latitude'
        lon_coord_fut = 'lon' if 'lon' in fut_pr.coords else 'longitude'
        
        # Handle longitude convention for future data
        if lon_coord_fut in fut_pr.coords:
            lon_vals = fut_pr[lon_coord_fut].values
            lon_min, lon_max = lon_vals.min(), lon_vals.max()
            if lon_min < 0:
                fut_pr = fut_pr.assign_coords({lon_coord_fut: (fut_pr[lon_coord_fut] % 360)})
                fut_pr = fut_pr.sortby(fut_pr[lon_coord_fut])
        
        # Select regional domain for future data
        fut_regional = fut_pr.sel(
            {lat_coord_fut: slice(REGION_LAT_BOUNDS[0], REGION_LAT_BOUNDS[1]),
             lon_coord_fut: slice(REGION_LON_BOUNDS[0], REGION_LON_BOUNDS[1])}
        )
        
        # Calculate regional weighted mean time series for future
        fut_ts = calculate_regional_weighted_mean(fut_regional, lat_coord_fut, lon_coord_fut)
        
        # Resample to annual means
        fut_annual = fut_ts.resample(time='Y').mean(skipna=True)
        
        if DEBUG:
            print(f"  [DEBUG]   Future annual data shape: {fut_annual.shape}")
            try:
                fut_time_start = str(fut_annual.time.values[0])
                fut_time_end = str(fut_annual.time.values[-1])
                print(f"  [DEBUG]   Future annual data time range: {fut_time_start} to {fut_time_end}")
            except:
                print(f"  [DEBUG]   Future annual data time range: {fut_annual.time.values[0]} to {fut_annual.time.values[-1]}")
        
        # Calculate period means
        hist_mask = (hist_annual.time >= HIST_PERIOD[0]) & (hist_annual.time <= HIST_PERIOD[1])
        fut_mask = (fut_annual.time >= FUT_PERIOD[0]) & (fut_annual.time <= FUT_PERIOD[1])
        
        if DEBUG:
            hist_count = hist_mask.sum().item()
            fut_count = fut_mask.sum().item()
            print(f"  [DEBUG]   Historical period data points: {hist_count}")
            print(f"  [DEBUG]   Future period data points: {fut_count}")
        
        hist_mean = hist_annual.sel(time=slice(HIST_PERIOD[0], HIST_PERIOD[1])).mean(skipna=True)
        fut_mean = fut_annual.sel(time=slice(FUT_PERIOD[0], FUT_PERIOD[1])).mean(skipna=True)
        
        if DEBUG:
            print(f"  [DEBUG]   Historical mean (kg/m²/s): {float(hist_mean.item()):.6f}")
            print(f"  [DEBUG]   Future mean (kg/m²/s): {float(fut_mean.item()):.6f}")
        
        # Calculate percentage change
        hist_mean_val = float(hist_mean.item())
        fut_mean_val = float(fut_mean.item())
        
        if hist_mean_val > 0:
            pct_change = ((fut_mean_val - hist_mean_val) / hist_mean_val * 100)
            if DEBUG:
                print(f"  [DEBUG]   Percentage change: {pct_change:.2f}%")
        else:
            print(f"    ✗ Invalid historical mean for {model_name}: {hist_mean_val}")
            return None
        
        # Convert to mm/day for reporting
        # Note: CMIP6 pr is typically in kg/m²/s, conversion factor is 86400
        hist_mean_mmday = (hist_mean_val * 86400)
        fut_mean_mmday = (fut_mean_val * 86400)
        
        if DEBUG:
            print(f"  [DEBUG]   Conversion factor check:")
            print(f"  [DEBUG]     Historical: {hist_mean_val:.6f} kg/m²/s × 86400 = {hist_mean_mmday:.2f} mm/day")
            print(f"  [DEBUG]     Future: {fut_mean_val:.6f} kg/m²/s × 86400 = {fut_mean_mmday:.2f} mm/day")
            print(f"  [DEBUG]     Absolute change: {fut_mean_mmday - hist_mean_mmday:.2f} mm/day")
        
        print(f"    ✓ Historical: {hist_mean_mmday:.2f} mm/day")
        print(f"    ✓ Future: {fut_mean_mmday:.2f} mm/day")
        print(f"    ✓ Change: {pct_change:+.1f}%")
        
        return {
            'model': model_name,
            'hist_precip_mmday': hist_mean_mmday,
            'fut_precip_mmday': fut_mean_mmday,
            'precip_change_pct': pct_change
        }
            
    except Exception as e:
        print(f"  ✗ Error processing {model_name}: {e}")
        if DEBUG:
            print(f"  [DEBUG]   Full traceback:")
            traceback.print_exc()
        return None

def process_model_data_flat(hist_files, ssp370_files, model_name):
    """Process a model's precipitation data from historical and ssp370 files (flat structure)"""
    if DEBUG:
        print(f"  [DEBUG] Processing model (flat): {model_name}")
        print(f"  [DEBUG]   Historical files: {len(hist_files)}")
        print(f"  [DEBUG]   SSP370 files: {len(ssp370_files)}")
    
    # Sort files by name to ensure chronological order
    hist_files_sorted = sorted(hist_files, key=lambda x: x.name)
    ssp370_files_sorted = sorted(ssp370_files, key=lambda x: x.name)
    
    try:
        print(f"  Processing {model_name}...")
        
        # Process historical files
        hist_datasets = []
        for nc_file in hist_files_sorted:
            if DEBUG:
                print(f"  [DEBUG]   Loading historical file: {nc_file.name}")
            try:
                ds = xr.open_dataset(nc_file)
                if 'pr' in ds.data_vars:
                    hist_datasets.append(ds)
                else:
                    ds.close()
            except Exception as e:
                if DEBUG:
                    print(f"  [DEBUG]   Error loading {nc_file.name}: {e}")
                continue
        
        # Process ssp370 files
        fut_datasets = []
        for nc_file in ssp370_files_sorted:
            if DEBUG:
                print(f"  [DEBUG]   Loading ssp370 file: {nc_file.name}")
            try:
                ds = xr.open_dataset(nc_file)
                if 'pr' in ds.data_vars:
                    fut_datasets.append(ds)
                else:
                    ds.close()
            except Exception as e:
                if DEBUG:
                    print(f"  [DEBUG]   Error loading {nc_file.name}: {e}")
                continue
        
        if not hist_datasets:
            print(f"  ✗ No valid historical datasets for {model_name}")
            return None
        if not fut_datasets:
            print(f"  ✗ No valid ssp370 datasets for {model_name}")
            return None
        
        # Combine historical datasets
        if len(hist_datasets) > 1:
            if DEBUG:
                print(f"  [DEBUG]   Concatenating {len(hist_datasets)} historical datasets")
            hist_pr = xr.concat([ds['pr'] for ds in hist_datasets], dim='time')
            for ds in hist_datasets:
                ds.close()
        else:
            hist_pr = hist_datasets[0]['pr']
            hist_datasets[0].close()
        
        # Combine ssp370 datasets
        if len(fut_datasets) > 1:
            if DEBUG:
                print(f"  [DEBUG]   Concatenating {len(fut_datasets)} ssp370 datasets")
            fut_pr = xr.concat([ds['pr'] for ds in fut_datasets], dim='time')
            for ds in fut_datasets:
                ds.close()
        else:
            fut_pr = fut_datasets[0]['pr']
            fut_datasets[0].close()
        
        # Process historical data (similar to process_model_data)
        pr_data_hist = hist_pr
        
        # Check coordinate names for historical
        lat_coord_hist = 'lat' if 'lat' in pr_data_hist.coords else 'latitude'
        lon_coord_hist = 'lon' if 'lon' in pr_data_hist.coords else 'longitude'
        
        if DEBUG:
            print(f"  [DEBUG]   Historical: Using lat_coord='{lat_coord_hist}', lon_coord='{lon_coord_hist}'")
            print(f"  [DEBUG]   Historical pr_data shape: {pr_data_hist.shape}")
            if 'time' in pr_data_hist.dims:
                time_vals = pr_data_hist.time.values
                try:
                    time_str_start = str(time_vals[0])
                    time_str_end = str(time_vals[-1])
                    print(f"  [DEBUG]   Historical time range: {time_str_start} to {time_str_end}")
                except:
                    print(f"  [DEBUG]   Historical time range: {time_vals[0]} to {time_vals[-1]}")
        
        # Handle longitude convention for historical
        if lon_coord_hist in pr_data_hist.coords:
            lon_vals = pr_data_hist[lon_coord_hist].values
            lon_min, lon_max = lon_vals.min(), lon_vals.max()
            if lon_min < 0:
                print(f"    Converting historical longitude from -180:180 to 0:360")
                pr_data_hist = pr_data_hist.assign_coords({lon_coord_hist: (pr_data_hist[lon_coord_hist] % 360)})
                pr_data_hist = pr_data_hist.sortby(pr_data_hist[lon_coord_hist])
        
        # Select regional domain for historical
        hist_regional = pr_data_hist.sel(
            {lat_coord_hist: slice(REGION_LAT_BOUNDS[0], REGION_LAT_BOUNDS[1]),
             lon_coord_hist: slice(REGION_LON_BOUNDS[0], REGION_LON_BOUNDS[1])}
        )
        
        # Calculate regional weighted mean time series for historical
        hist_ts = calculate_regional_weighted_mean(hist_regional, lat_coord_hist, lon_coord_hist)
        
        # Resample to annual means for historical
        hist_annual = hist_ts.resample(time='Y').mean(skipna=True)
        
        # Process future data (ssp370)
        pr_data_fut = fut_pr
        
        # Check coordinate names for future
        lat_coord_fut = 'lat' if 'lat' in pr_data_fut.coords else 'latitude'
        lon_coord_fut = 'lon' if 'lon' in pr_data_fut.coords else 'longitude'
        
        if DEBUG:
            print(f"  [DEBUG]   Future: Using lat_coord='{lat_coord_fut}', lon_coord='{lon_coord_fut}'")
            print(f"  [DEBUG]   Future pr_data shape: {pr_data_fut.shape}")
            if 'time' in pr_data_fut.dims:
                time_vals = pr_data_fut.time.values
                try:
                    time_str_start = str(time_vals[0])
                    time_str_end = str(time_vals[-1])
                    print(f"  [DEBUG]   Future time range: {time_str_start} to {time_str_end}")
                except:
                    print(f"  [DEBUG]   Future time range: {time_vals[0]} to {time_vals[-1]}")
        
        # Handle longitude convention for future
        if lon_coord_fut in pr_data_fut.coords:
            lon_vals = pr_data_fut[lon_coord_fut].values
            lon_min, lon_max = lon_vals.min(), lon_vals.max()
            if lon_min < 0:
                print(f"    Converting future longitude from -180:180 to 0:360")
                pr_data_fut = pr_data_fut.assign_coords({lon_coord_fut: (pr_data_fut[lon_coord_fut] % 360)})
                pr_data_fut = pr_data_fut.sortby(pr_data_fut[lon_coord_fut])
        
        # Select regional domain for future
        fut_regional = pr_data_fut.sel(
            {lat_coord_fut: slice(REGION_LAT_BOUNDS[0], REGION_LAT_BOUNDS[1]),
             lon_coord_fut: slice(REGION_LON_BOUNDS[0], REGION_LON_BOUNDS[1])}
        )
        
        # Calculate regional weighted mean time series for future
        fut_ts = calculate_regional_weighted_mean(fut_regional, lat_coord_fut, lon_coord_fut)
        
        # Resample to annual means for future
        fut_annual = fut_ts.resample(time='Y').mean(skipna=True)
        
        # Calculate period means
        hist_mean = hist_annual.sel(time=slice(HIST_PERIOD[0], HIST_PERIOD[1])).mean(skipna=True)
        fut_mean = fut_annual.sel(time=slice(FUT_PERIOD[0], FUT_PERIOD[1])).mean(skipna=True)
        
        # Calculate percentage change
        hist_mean_val = float(hist_mean.item())
        fut_mean_val = float(fut_mean.item())
        
        if hist_mean_val > 0:
            pct_change = ((fut_mean_val - hist_mean_val) / hist_mean_val * 100)
        else:
            print(f"    ✗ Invalid historical mean for {model_name}: {hist_mean_val}")
            return None
        
        # Convert to mm/day
        hist_mean_mmday = (hist_mean_val * 86400)
        fut_mean_mmday = (fut_mean_val * 86400)
        
        print(f"    ✓ Historical: {hist_mean_mmday:.2f} mm/day")
        print(f"    ✓ Future: {fut_mean_mmday:.2f} mm/day")
        print(f"    ✓ Change: {pct_change:+.1f}%")
        
        return {
            'model': model_name,
            'hist_precip_mmday': hist_mean_mmday,
            'fut_precip_mmday': fut_mean_mmday,
            'precip_change_pct': pct_change
        }
        
    except Exception as e:
        print(f"  ✗ Error processing {model_name}: {e}")
        if DEBUG:
            print(f"  [DEBUG]   Full traceback:")
            traceback.print_exc()
        return None

def main():
    print("=== CMIP6 Precipitation Trend Analysis ===")
    print(f"Data directory: {CMIP6_DATA_DIR}")
    print(f"Regional bounds: {REGION_LAT_BOUNDS[0]}°-{REGION_LAT_BOUNDS[1]}°N, {REGION_LON_BOUNDS[0]}-{REGION_LON_BOUNDS[1]}°E")
    print(f"Historical period: {HIST_PERIOD[0]} to {HIST_PERIOD[1]}")
    print(f"Future period: {FUT_PERIOD[0]} to {FUT_PERIOD[1]}")
    print(f"Debug mode: {DEBUG}")
    print()
    
    # Resolve absolute path for better debugging
    script_dir = Path(__file__).parent.absolute()
    data_dir_abs = (script_dir / CMIP6_DATA_DIR).resolve()
    
    if DEBUG:
        print(f"[DEBUG] Script directory: {script_dir}")
        print(f"[DEBUG] Resolved data directory: {data_dir_abs}")
        print(f"[DEBUG] Data directory exists: {data_dir_abs.exists()}")
    
    # Check if primary data directory exists, otherwise try alternatives
    data_dir_to_use = None
    flat_structure = False
    
    if os.path.exists(CMIP6_DATA_DIR):
        data_dir_to_use = CMIP6_DATA_DIR
        if DEBUG:
            print(f"[DEBUG] Using primary data directory: {data_dir_to_use}")
    else:
        print(f"⚠️  Primary data directory not found: {CMIP6_DATA_DIR}")
        print(f"   (Resolved to: {data_dir_abs})")
        
        # Check alternative locations
        alt_paths = [
            '../data/model_data/pr',
            'data/cmip6_pr_ssp370',
            'data/model_data/pr'
        ]
        print(f"\n   Checking alternative paths...")
        for alt_path in alt_paths:
            alt_abs = (script_dir / alt_path).resolve()
            if alt_abs.exists():
                print(f"   ✓ Found: {alt_path} -> {alt_abs}")
                # Check if it's a flat structure (files) or subdirectory structure
                contents = list(alt_abs.iterdir())
                has_dirs = any(item.is_dir() for item in contents)
                has_files = any(item.is_file() and item.suffix == '.nc' for item in contents)
                
                if has_files and not has_dirs:
                    print(f"   → Detected flat file structure")
                    data_dir_to_use = alt_path
                    flat_structure = True
                    break
                elif has_dirs:
                    print(f"   → Detected subdirectory structure")
                    data_dir_to_use = alt_path
                    break
        
        if data_dir_to_use is None:
            print(f"\n❌ No suitable data directory found")
            return
    
    data_path = Path(data_dir_to_use)
    
    # Handle two different data structures
    if flat_structure:
        # Flat structure: all files in one directory, need to group by model name
        print(f"\n📁 Processing flat file structure from: {data_path}")
        all_nc_files = list(data_path.glob('*.nc'))
        ssp370_files = [f for f in all_nc_files if 'ssp370' in f.name]
        
        if DEBUG:
            print(f"[DEBUG] Found {len(all_nc_files)} total .nc files")
            print(f"[DEBUG] Found {len(ssp370_files)} ssp370 files")
        
        # Group files by model name and experiment type
        # Format: pr_Amon_MODELNAME_ssp370_... or pr_Amon_MODELNAME_historical_...
        model_files_hist = {}
        model_files_ssp370 = {}
        
        for nc_file in all_nc_files:
            parts = nc_file.name.split('_')
            if len(parts) >= 3:
                # Find the model name and experiment type
                model_name = None
                experiment = None
                
                for i, part in enumerate(parts):
                    if part in ['ssp370', 'historical']:
                        experiment = part
                        if i > 0:
                            model_name = parts[i-1]
                            break
                
                if model_name and experiment:
                    if experiment == 'historical':
                        if model_name not in model_files_hist:
                            model_files_hist[model_name] = []
                        model_files_hist[model_name].append(nc_file)
                    elif experiment == 'ssp370':
                        if model_name not in model_files_ssp370:
                            model_files_ssp370[model_name] = []
                        model_files_ssp370[model_name].append(nc_file)
        
        # Find models that have both historical and ssp370 files
        common_models = set(model_files_hist.keys()) & set(model_files_ssp370.keys())
        
        if DEBUG:
            print(f"[DEBUG] Found {len(model_files_hist)} models with historical files")
            print(f"[DEBUG] Found {len(model_files_ssp370)} models with ssp370 files")
            print(f"[DEBUG] Found {len(common_models)} models with both historical and ssp370 files")
        
        model_files = {model: {'hist': model_files_hist[model], 'ssp370': model_files_ssp370[model]} 
                      for model in common_models}
        
        if DEBUG:
            print(f"[DEBUG] Processing {len(model_files)} models with both historical and ssp370 files:")
            for model, file_dict in list(model_files.items())[:5]:
                print(f"[DEBUG]   {model}: {len(file_dict['hist'])} historical, {len(file_dict['ssp370'])} ssp370")
        
        # Process each model
        results = []
        successful = 0
        failed = 0
        
        for model_name, file_dict in sorted(model_files.items()):
            hist_files = file_dict['hist']
            ssp370_files = file_dict['ssp370']
            if DEBUG:
                if len(hist_files) > 1 or len(ssp370_files) > 1:
                    print(f"  [DEBUG] Model {model_name}: {len(hist_files)} historical files, {len(ssp370_files)} ssp370 files")
            result = process_model_data_flat(hist_files, ssp370_files, model_name)
            if result:
                results.append(result)
                successful += 1
            else:
                failed += 1
    else:
        # Subdirectory structure: one directory per model
        model_dirs = [d for d in data_path.iterdir() 
                      if d.is_dir() and not d.name.startswith('.')]
        
        if DEBUG:
            print(f"[DEBUG] Found {len(model_dirs)} model directories:")
            for md in sorted(model_dirs)[:5]:  # Show first 5
                print(f"[DEBUG]   - {md.name}")
            if len(model_dirs) > 5:
                print(f"[DEBUG]   ... and {len(model_dirs) - 5} more")
        
        if not model_dirs:
            print(f"❌ No model directories found in {data_dir_to_use}")
            print(f"   Directory contents:")
            try:
                contents = list(data_path.iterdir())
                for item in contents[:10]:
                    item_type = "DIR" if item.is_dir() else "FILE"
                    print(f"     {item_type}: {item.name}")
            except Exception as e:
                print(f"     Error listing contents: {e}")
            return
        
        print(f"Found {len(model_dirs)} model directories")
        
        # Process each model
        results = []
        successful = 0
        failed = 0
        
        for model_dir in sorted(model_dirs):
            result = process_model_data(model_dir)
            if result:
                results.append(result)
                successful += 1
            else:
                failed += 1
    
    # Create results DataFrame
    if results:
        df = pd.DataFrame(results)
        
        # Save to CSV
        os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
        df.to_csv(OUTPUT_FILE, index=False)
        
        print(f"\n📊 Summary:")
        print(f"✅ Successfully processed: {successful} models")
        print(f"❌ Failed: {failed} models")
        print(f"📁 Results saved to: {OUTPUT_FILE}")
        
        # Show some statistics
        print(f"\n📈 Precipitation change statistics:")
        print(f"   Mean change: {df['precip_change_pct'].mean():+.1f}%")
        print(f"   Range: {df['precip_change_pct'].min():+.1f}% to {df['precip_change_pct'].max():+.1f}%")
        print(f"   Std dev: {df['precip_change_pct'].std():.1f}%")
        
        # Show models by change magnitude
        print(f"\n🌧️  Models by precipitation change:")
        sorted_df = df.sort_values('precip_change_pct')
        for _, row in sorted_df.iterrows():
            print(f"   {row['model']:15s}: {row['precip_change_pct']:+5.1f}%")
    
    else:
        print("❌ No models successfully processed")

if __name__ == '__main__':
    main() 