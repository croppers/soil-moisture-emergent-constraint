#!/usr/bin/env python3
"""
Test: Matching Seasonal precipitation change vs Seasonal SM change (CMIP6 only)
Simple 4-panel scatter plot (DJF, MAM, JJA, SON)
"""

import os
import sys
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configuration
CMIP6_DATA_DIR = 'data/model_data/pr'
OUTPUT_DIR = 'output/figures'

# Regional bounds
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)

# Season definitions
SEASONS = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11]
}

def get_regional_mean_series(data_array, lat_bounds, lon_bounds_180):
    """Calculate regional mean time series from a DataArray."""
    processed_da = data_array.copy()
    
    # Find coordinate names
    lat_coord_names = ['lat', 'latitude', 'nav_lat', 'LATITUDE', 'LAT', 'lat2d']
    lon_coord_names = ['lon', 'longitude', 'nav_lon', 'LONGITUDE', 'LON', 'lon2d']
    
    actual_lat_coord, actual_lon_coord = None, None
    for lc_name in lat_coord_names:
        if lc_name in processed_da.coords or lc_name in processed_da.dims:
            actual_lat_coord = lc_name
            break
    for lc_name in lon_coord_names:
        if lc_name in processed_da.coords or lc_name in processed_da.dims:
            actual_lon_coord = lc_name
            break
    
    if not actual_lat_coord or not actual_lon_coord:
        return None
    
    # Handle 2D coordinates
    if processed_da[actual_lat_coord].ndim == 2 and processed_da[actual_lon_coord].ndim == 2:
        lat_vals = processed_da[actual_lat_coord].values
        lon_vals = processed_da[actual_lon_coord].values
        if np.any(lon_vals > 180):
            lon_vals = ((lon_vals + 180) % 360) - 180
        mask = (
            (lat_vals >= lat_bounds[0]) & (lat_vals <= lat_bounds[1]) &
            (lon_vals >= lon_bounds_180[0]) & (lon_vals <= lon_bounds_180[1])
        )
        masked_data = processed_da.where(mask)
        return masked_data.mean(dim=[actual_lat_coord, actual_lon_coord], skipna=True)
    
    # Handle 1D coordinates
    if np.any(processed_da[actual_lon_coord] > 180):
        processed_da = processed_da.assign_coords(
            {actual_lon_coord: (((processed_da[actual_lon_coord] + 180) % 360) - 180)}
        )
    
    mask = (
        (processed_da[actual_lat_coord] >= lat_bounds[0]) &
        (processed_da[actual_lat_coord] <= lat_bounds[1]) &
        (processed_da[actual_lon_coord] >= lon_bounds_180[0]) &
        (processed_da[actual_lon_coord] <= lon_bounds_180[1])
    )
    
    selected_region = processed_da.where(mask, drop=False)
    if not selected_region.notnull().any():
        return None
    
    spatial_dims = [d for d in processed_da.dims if d in [actual_lat_coord, actual_lon_coord]]
    if not spatial_dims:
        spatial_dims = [d for d in processed_da.dims if 'time' not in d.lower() and d not in ['month', 'bnds', 'lev']]
        
    try:
        return selected_region.mean(dim=spatial_dims, skipna=True)
    except:
        return None

def get_seasonal_precipitation_change(model_name):
    """Get seasonal precipitation change for a single model (CMIP6)."""
    model_path = Path(CMIP6_DATA_DIR)
    
    # Search recursively in CMIP6_DATA_DIR for matching files
    all_nc_files = list(model_path.rglob('*.nc'))
    hist_files = []
    fut_files = []
    
    for f in all_nc_files:
        if 'pr_Amon_' in f.name and model_name.lower() in f.name.lower():
            if 'historical' in f.name:
                hist_files.append(f)
            elif 'ssp370' in f.name:
                fut_files.append(f)
                
    hist_files = sorted(hist_files)
    fut_files = sorted(fut_files)
    
    if not hist_files or not fut_files:
        return None
    
    try:
        # Load historical
        hist_datasets = []
        for f in hist_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars: hist_datasets.append(ds['pr'])
                ds.close()
            except: continue
        if not hist_datasets: return None
        hist_data = xr.concat(hist_datasets, dim='time').sortby('time')
        hist_data = hist_data.sel(time=(hist_data['time.year'] >= 1980) & (hist_data['time.year'] <= 2014))
        
        # Load future
        fut_datasets = []
        for f in fut_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars: fut_datasets.append(ds['pr'])
                ds.close()
            except: continue
        if not fut_datasets: return None
        fut_data = xr.concat(fut_datasets, dim='time').sortby('time')
        fut_data = fut_data.sel(time=(fut_data['time.year'] >= 2070) & (fut_data['time.year'] <= 2099))
        
        # Regional means
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None: return None
        
        # Check units
        hist_mean_val = float(hist_regional.mean().item())
        scale_factor = 86400 if hist_mean_val < 0.01 else 1.0
        
        changes = {}
        
        # Seasonal changes
        for season, months in SEASONS.items():
            h_seas = hist_regional.sel(time=hist_regional['time.month'].isin(months))
            f_seas = fut_regional.sel(time=fut_regional['time.month'].isin(months))
            
            if h_seas.size > 0 and f_seas.size > 0:
                h_val = float(h_seas.mean().item()) * scale_factor
                f_val = float(f_seas.mean().item()) * scale_factor
                changes[season] = f_val - h_val
        
        return changes
        
    except Exception as e:
        return None

def get_seasonal_sm_change_data():
    """Get seasonal soil moisture change data (CMIP6 only)."""
    sm_data = {}
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
            
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    hist_models_orig = ds_hist.model.values
                    fut_models_orig = ds_fut.model.values
                    
                    hist_models_upper = {str(m).upper(): m for m in hist_models_orig}
                    fut_models_upper = {str(m).upper(): m for m in fut_models_orig}
                    
                    common_models = set(hist_models_upper.keys()) & set(fut_models_upper.keys())
                    
                    for model_upper in common_models:
                        try:
                            h_name = hist_models_upper[model_upper]
                            f_name = fut_models_upper[model_upper]
                            
                            hist_ts = ds_hist['regional_mean_sm'].sel(model=h_name)
                            fut_ts = ds_fut['regional_mean_sm'].sel(model=f_name)
                            
                            h_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & (hist_ts['time.year'] <= 2014))
                            f_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & (fut_ts['time.year'] <= 2099))
                            
                            if h_data.size > 0 and f_data.size > 0:
                                changes = {}
                                for season, months in SEASONS.items():
                                    h_seas = h_data.sel(time=h_data['time.month'].isin(months))
                                    f_seas = f_data.sel(time=f_data['time.month'].isin(months))
                                    
                                    if h_seas.size > 0 and f_seas.size > 0:
                                        h_mean = float(h_seas.mean().item())
                                        f_mean = float(f_seas.mean().item())
                                        if h_mean != 0:
                                            changes[season] = ((f_mean - h_mean) / h_mean) * 100.0
                                
                                if changes:
                                    sm_data[model_upper] = changes
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    return sm_data

def main():
    print("=== CMIP6 Seasonal Precip vs Seasonal SM Analysis ===\n")
    
    # 1. Get SM Data
    print("Loading CMIP6 SM data...")
    sm_data = get_seasonal_sm_change_data()
    print(f"  Found SM data for {len(sm_data)} models")
    
    # 2. Get PR Data
    all_models_upper = sorted(list(sm_data.keys()))
    print(f"\nProcessing precipitation for {len(all_models_upper)} models...")
    
    plot_data = []
    
    for model_upper in all_models_upper:
        pr_changes = get_seasonal_precipitation_change(model_upper)
        if pr_changes:
            sm_changes = sm_data[model_upper]
            row = {'model': model_upper}
            for season in ['DJF', 'MAM', 'JJA', 'SON']:
                if season in pr_changes and season in sm_changes:
                    row[f'PR_{season}'] = pr_changes[season]
                    row[f'SM_{season}'] = sm_changes[season]
            plot_data.append(row)
            print(f"  ✓ Found PR for {model_upper}")
            
    df = pd.DataFrame(plot_data)
    print(f"\nPlotting {len(df)} models")

    # Figure layout: 2x2
    seasons = ['DJF', 'MAM', 'JJA', 'SON']
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    for i, season in enumerate(seasons):
        ax = axes[i]
        if not df.empty:
            pr_col = f'PR_{season}'
            sm_col = f'SM_{season}'
            sub_df = df[[pr_col, sm_col]].dropna()
            
            if len(sub_df) >= 2:
                x, y = sub_df[pr_col].values, sub_df[sm_col].values
                slope, intercept, r, p, _ = stats.linregress(x, y)
                
                ax.scatter(x, y, alpha=0.7, edgecolor='black', s=50)
                x_line = np.linspace(x.min(), x.max(), 100)
                ax.plot(x_line, slope * x_line + intercept, 'r--', linewidth=1.5)
                ax.set_title(f'{season}\nR={r:.2f}, p={p:.3f}', fontsize=12, fontweight='bold')
            else:
                ax.text(0.5, 0.5, 'Insufficient Data', ha='center')
        else:
            ax.text(0.5, 0.5, 'No Data', ha='center')
            
        ax.set_xlabel(f'{season} PR Change (mm/day)', fontsize=10)
        ax.set_ylabel(f'{season} SM Change (%)', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()
    outfile = os.path.join(OUTPUT_DIR, 'cmip6_seasonal_precip_vs_sm_4panel.png')
    plt.savefig(outfile, dpi=300)
    print(f"\nSaved figure to {outfile}")

if __name__ == '__main__':
    main()


