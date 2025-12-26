#!/usr/bin/env python3
"""
Plot monthly climatology of precipitation and soil moisture for CMIP6 models.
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

# Time periods
HIST_PERIOD = ('1980-01-01', '2014-12-31')

def get_regional_mean_series(data_array, lat_bounds, lon_bounds_180):
    """Calculate regional mean time series from a DataArray."""
    processed_da = data_array.copy()
    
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
        spatial_dims = [d for d in processed_da.dims if d not in ['time', 'month', 'bnds', 'lev']]
        
    try:
        return selected_region.mean(dim=spatial_dims, skipna=True)
    except:
        return None

def get_precipitation_monthly_climatology():
    """Get monthly climatology of precipitation for all CMIP6 models."""
    model_path = Path(CMIP6_DATA_DIR)
    all_nc_files = list(model_path.rglob('*.nc'))
    
    hist_files = []
    for f in all_nc_files:
        if 'pr_Amon_' in f.name and 'historical' in f.name:
            hist_files.append(f)
    
    # Group by model
    model_files = {}
    for f in hist_files:
        parts = f.name.split('_')
        if len(parts) >= 3:
            model_name = parts[2]
            if model_name not in model_files:
                model_files[model_name] = []
            model_files[model_name].append(f)
    
    print(f"Found {len(model_files)} models with precipitation data\n")
    
    all_monthly_means = []
    
    for model_name, files in sorted(model_files.items()):
        try:
            # Load all files for this model
            datasets = []
            for f in sorted(files):
                try:
                    ds = xr.open_dataset(f, decode_times=True)
                    if 'pr' in ds.data_vars:
                        datasets.append(ds['pr'])
                    ds.close()
                except:
                    continue
            
            if not datasets:
                continue
            
            # Concatenate and select historical period
            data = xr.concat(datasets, dim='time').sortby('time')
            data = data.sel(time=(data['time.year'] >= 1980) & (data['time.year'] <= 2014))
            
            # Regional mean
            regional = get_regional_mean_series(data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
            if regional is None:
                continue
            
            # Check units and convert if needed
            mean_val = float(regional.mean().item())
            if mean_val < 0.01:  # Likely in kg/m²/s
                regional = regional * 86400  # Convert to mm/day
            
            # Calculate monthly climatology
            monthly_clim = regional.groupby('time.month').mean()
            
            # Store as array
            monthly_values = []
            for month in range(1, 13):
                if month in monthly_clim.month.values:
                    monthly_values.append(float(monthly_clim.sel(month=month).item()))
                else:
                    monthly_values.append(np.nan)
            
            all_monthly_means.append(monthly_values)
            print(f"  ✓ {model_name}: {len(monthly_values)} months")
            
        except Exception as e:
            print(f"  ✗ {model_name}: Error - {e}")
            continue
    
    if not all_monthly_means:
        return None
    
    # Convert to array and calculate mean and std across models
    monthly_array = np.array(all_monthly_means)
    monthly_mean = np.nanmean(monthly_array, axis=0)
    monthly_std = np.nanstd(monthly_array, axis=0)
    monthly_min = np.nanmin(monthly_array, axis=0)
    monthly_max = np.nanmax(monthly_array, axis=0)
    
    return {
        'mean': monthly_mean,
        'std': monthly_std,
        'min': monthly_min,
        'max': monthly_max,
        'individual': monthly_array,
        'n_models': len(all_monthly_means)
    }

def get_soil_moisture_monthly_climatology():
    """Get monthly climatology of soil moisture for all CMIP6 models."""
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds:
            if 'model' not in ds.dims:
                return None
            
            models = ds.model.values
            all_monthly_means = []
            
            print(f"\nProcessing {len(models)} models for soil moisture...\n")
            
            for model in models:
                try:
                    sm_ts = ds['regional_mean_sm'].sel(model=model)
                    
                    # Select historical period
                    sm_data = sm_ts.sel(time=(sm_ts['time.year'] >= 1980) & (sm_ts['time.year'] <= 2014))
                    
                    if sm_data.size == 0:
                        continue
                    
                    # Calculate monthly climatology
                    monthly_clim = sm_data.groupby('time.month').mean()
                    
                    # Store as array
                    monthly_values = []
                    for month in range(1, 13):
                        if month in monthly_clim.month.values:
                            monthly_values.append(float(monthly_clim.sel(month=month).item()))
                        else:
                            monthly_values.append(np.nan)
                    
                    all_monthly_means.append(monthly_values)
                    print(f"  ✓ {str(model)}: {len(monthly_values)} months")
                    
                except Exception as e:
                    print(f"  ✗ {str(model)}: Error - {e}")
                    continue
        
        if not all_monthly_means:
            return None
        
        # Convert to array and calculate statistics
        monthly_array = np.array(all_monthly_means)
        monthly_mean = np.nanmean(monthly_array, axis=0)
        monthly_std = np.nanstd(monthly_array, axis=0)
        monthly_min = np.nanmin(monthly_array, axis=0)
        monthly_max = np.nanmax(monthly_array, axis=0)
        
        return {
            'mean': monthly_mean,
            'std': monthly_std,
            'min': monthly_min,
            'max': monthly_max,
            'individual': monthly_array,
            'n_models': len(all_monthly_means)
        }
        
    except Exception as e:
        print(f"Error loading SM data: {e}")
        return None

def main():
    print("=== Monthly Climatology of Precipitation and Soil Moisture ===\n")
    
    # Get precipitation climatology
    print("Processing precipitation data...")
    pr_clim = get_precipitation_monthly_climatology()
    
    # Get soil moisture climatology
    print("\nProcessing soil moisture data...")
    sm_clim = get_soil_moisture_monthly_climatology()
    
    if pr_clim is None or sm_clim is None:
        print("Error: Could not load data")
        return
    
    print(f"\nPrecipitation: {pr_clim['n_models']} models")
    print(f"Soil Moisture: {sm_clim['n_models']} models")
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    months = np.arange(1, 13)
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    # Plot 1: Precipitation
    ax1.plot(months, pr_clim['mean'], 'o-', color='#1f77b4', linewidth=2, 
             markersize=8, label='Mean', zorder=3)
    ax1.fill_between(months, pr_clim['min'], pr_clim['max'], 
                     alpha=0.2, color='#1f77b4', label='Model range')
    ax1.fill_between(months, 
                     pr_clim['mean'] - pr_clim['std'], 
                     pr_clim['mean'] + pr_clim['std'],
                     alpha=0.3, color='#1f77b4', label='±1 std dev')
    
    ax1.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Precipitation (mm/day)', fontsize=12, fontweight='bold')
    ax1.set_title(f'Monthly Precipitation Climatology (1980-2014)\n{pr_clim["n_models"]} CMIP6 Models', 
                 fontsize=13, fontweight='bold')
    ax1.set_xticks(months)
    ax1.set_xticklabels(month_names, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='best', fontsize=10)
    ax1.set_xlim([0.5, 12.5])
    
    # Plot 2: Soil Moisture
    ax2.plot(months, sm_clim['mean'], 'o-', color='#d62728', linewidth=2, 
             markersize=8, label='Mean', zorder=3)
    ax2.fill_between(months, sm_clim['min'], sm_clim['max'], 
                     alpha=0.2, color='#d62728', label='Model range')
    ax2.fill_between(months, 
                     sm_clim['mean'] - sm_clim['std'], 
                     sm_clim['mean'] + sm_clim['std'],
                     alpha=0.3, color='#d62728', label='±1 std dev')
    
    ax2.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Soil Moisture (kg/m²)', fontsize=12, fontweight='bold')
    ax2.set_title(f'Monthly Soil Moisture Climatology (1980-2014)\n{sm_clim["n_models"]} CMIP6 Models', 
                 fontsize=13, fontweight='bold')
    ax2.set_xticks(months)
    ax2.set_xticklabels(month_names, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend(loc='best', fontsize=10)
    ax2.set_xlim([0.5, 12.5])
    
    plt.tight_layout()
    
    outfile = os.path.join(OUTPUT_DIR, 'monthly_climatology_precip_sm.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"\nSaved figure to {outfile}")
    
    # Also create a combined plot with dual y-axes
    fig2, ax = plt.subplots(figsize=(12, 6))
    
    # Precipitation on left axis
    ax1_twin = ax
    line1 = ax1_twin.plot(months, pr_clim['mean'], 'o-', color='#1f77b4', 
                         linewidth=2, markersize=8, label='Precipitation')
    ax1_twin.fill_between(months, 
                          pr_clim['mean'] - pr_clim['std'], 
                          pr_clim['mean'] + pr_clim['std'],
                          alpha=0.2, color='#1f77b4')
    ax1_twin.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax1_twin.set_ylabel('Precipitation (mm/day)', fontsize=12, fontweight='bold', color='#1f77b4')
    ax1_twin.tick_params(axis='y', labelcolor='#1f77b4')
    ax1_twin.set_xticks(months)
    ax1_twin.set_xticklabels(month_names, rotation=45, ha='right')
    ax1_twin.grid(True, alpha=0.3, linestyle='--', axis='x')
    ax1_twin.set_xlim([0.5, 12.5])
    
    # Soil moisture on right axis
    ax2_twin = ax1_twin.twinx()
    line2 = ax2_twin.plot(months, sm_clim['mean'], 's-', color='#d62728', 
                         linewidth=2, markersize=8, label='Soil Moisture')
    ax2_twin.fill_between(months, 
                          sm_clim['mean'] - sm_clim['std'], 
                          sm_clim['mean'] + sm_clim['std'],
                          alpha=0.2, color='#d62728')
    ax2_twin.set_ylabel('Soil Moisture (kg/m²)', fontsize=12, fontweight='bold', color='#d62728')
    ax2_twin.tick_params(axis='y', labelcolor='#d62728')
    
    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1_twin.legend(lines, labels, loc='upper left', fontsize=11)
    
    ax1_twin.set_title('Monthly Climatology: Precipitation and Soil Moisture (1980-2014)\n' +
                      f'{pr_clim["n_models"]} CMIP6 Models', 
                      fontsize=13, fontweight='bold')
    
    plt.tight_layout()
    
    outfile2 = os.path.join(OUTPUT_DIR, 'monthly_climatology_combined.png')
    plt.savefig(outfile2, dpi=300, bbox_inches='tight')
    print(f"Saved combined figure to {outfile2}")
    
    # Print summary statistics
    print("\n=== Summary Statistics ===")
    print(f"\nPrecipitation (mm/day):")
    print(f"  Annual mean: {np.mean(pr_clim['mean']):.3f}")
    print(f"  Peak month: {month_names[np.argmax(pr_clim['mean'])]} ({np.max(pr_clim['mean']):.3f} mm/day)")
    print(f"  Minimum month: {month_names[np.argmin(pr_clim['mean'])]} ({np.min(pr_clim['mean']):.3f} mm/day)")
    print(f"  Seasonal range: {np.max(pr_clim['mean']) - np.min(pr_clim['mean']):.3f} mm/day")
    
    print(f"\nSoil Moisture (kg/m²):")
    print(f"  Annual mean: {np.mean(sm_clim['mean']):.3f}")
    print(f"  Peak month: {month_names[np.argmax(sm_clim['mean'])]} ({np.max(sm_clim['mean']):.3f} kg/m²)")
    print(f"  Minimum month: {month_names[np.argmin(sm_clim['mean'])]} ({np.min(sm_clim['mean']):.3f} kg/m²)")
    print(f"  Seasonal range: {np.max(sm_clim['mean']) - np.min(sm_clim['mean']):.3f} kg/m²")
    
    # Calculate correlation between monthly PR and SM
    pr_sm_corr = np.corrcoef(pr_clim['mean'], sm_clim['mean'])[0, 1]
    print(f"\nCorrelation between monthly PR and SM climatology: {pr_sm_corr:.3f}")

if __name__ == '__main__':
    main()












