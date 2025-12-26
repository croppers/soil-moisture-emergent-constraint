#!/usr/bin/env python3
"""
Plot: DJF Precipitation Change vs MAM SM Change
Focus on the strongest and only statistically significant correlation.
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
FUT_PERIOD = ('2070-01-01', '2099-12-31')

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
    
    if processed_da[actual_lat_coord].ndim == 2 and processed_da[actual_lon_coord].ndim == 2:
        lat_vals = processed_da[actual_lat_coord].values
        lon_vals = processed_da[actual_lon_coord].values
        
        if np.any(lon_vals > 180):
            lon_vals = ((lon_vals + 180) % 360) - 180
        
        mask = (
            (lat_vals >= lat_bounds[0]) &
            (lat_vals <= lat_bounds[1]) &
            (lon_vals >= lon_bounds_180[0]) &
            (lon_vals <= lon_bounds_180[1])
        )
        
        masked_data = processed_da.where(mask)
        return masked_data.mean(dim=[actual_lat_coord, actual_lon_coord], skipna=True)
    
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
    
    spatial_dims_to_reduce = []
    if processed_da[actual_lat_coord].ndim == 1 and actual_lat_coord in processed_da.dims:
        spatial_dims_to_reduce.append(actual_lat_coord)
    if processed_da[actual_lon_coord].ndim == 1 and actual_lon_coord in processed_da.dims:
        spatial_dims_to_reduce.append(actual_lon_coord)
    
    if len(spatial_dims_to_reduce) < 2:
        non_time_dims = [d for d in processed_da.dims if 'time' not in d.lower() and d not in ['month', 'bnds', 'lev']]
        if len(non_time_dims) >= 2:
            spatial_dims_to_reduce = non_time_dims[:2]
        else:
            return None
    
    try:
        regional_series = selected_region.mean(dim=spatial_dims_to_reduce, skipna=True)
        return regional_series
    except Exception:
        return None

def get_djf_precip_change(model_name):
    """Get DJF precipitation change for a model."""
    model_path = Path(CMIP6_DATA_DIR)
    
    # Look in both main directory and subdirectories
    hist_files = sorted(list(model_path.glob(f'pr_Amon_{model_name}_historical*.nc')) + 
                       list(model_path.glob(f'{model_name}/pr_Amon_{model_name}_historical*.nc')))
    fut_files = sorted(list(model_path.glob(f'pr_Amon_{model_name}_ssp370*.nc')) + 
                      list(model_path.glob(f'{model_name}/pr_Amon_{model_name}_ssp370*.nc')))
    
    if not hist_files or not fut_files:
        return None
    
    try:
        hist_datasets = []
        for f in hist_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars:
                    hist_datasets.append(ds['pr'])
                ds.close()
            except:
                continue
        
        if not hist_datasets:
            return None
        
        hist_data = xr.concat(hist_datasets, dim='time').sortby('time')
        # Use year-based selection to handle different calendars
        hist_data = hist_data.sel(time=(hist_data['time.year'] >= 1980) & 
                                  (hist_data['time.year'] <= 2014))
        
        fut_datasets = []
        for f in fut_files:
            try:
                ds = xr.open_dataset(f, decode_times=True)
                if 'pr' in ds.data_vars:
                    fut_datasets.append(ds['pr'])
                ds.close()
            except:
                continue
        
        if not fut_datasets:
            return None
        
        fut_data = xr.concat(fut_datasets, dim='time').sortby('time')
        # Use year-based selection to handle different calendars
        fut_data = fut_data.sel(time=(fut_data['time.year'] >= 2070) & 
                               (fut_data['time.year'] <= 2099))
        
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None:
            return None
        
        # DJF months
        djf_months = SEASONS['DJF']
        hist_djf = hist_regional.sel(time=hist_regional['time.month'].isin(djf_months))
        fut_djf = fut_regional.sel(time=fut_regional['time.month'].isin(djf_months))
        
        if hist_djf.time.size == 0 or fut_djf.time.size == 0:
            return None
        
        hist_mean = float(hist_djf.mean(dim='time', skipna=True).item())
        fut_mean = float(fut_djf.mean(dim='time', skipna=True).item())
        
        return fut_mean - hist_mean
        
    except Exception as e:
        return None

def get_mam_sm_change(model_name):
    """Get MAM SM change for a model."""
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' not in ds_hist.dims or 'model' not in ds_fut.dims:
                    return None
                
                hist_models = [str(m).upper() for m in ds_hist.model.values]
                fut_models = [str(m).upper() for m in ds_fut.model.values]
                
                model_key = model_name.upper()
                if model_key not in hist_models or model_key not in fut_models:
                    return None
                
                hist_model_name = [m for m in ds_hist.model.values if str(m).upper() == model_key][0]
                fut_model_name = [m for m in ds_fut.model.values if str(m).upper() == model_key][0]
                
                hist_ts = ds_hist['regional_mean_sm'].sel(model=hist_model_name)
                fut_ts = ds_fut['regional_mean_sm'].sel(model=fut_model_name)
                
                hist_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & 
                                       (hist_ts['time.year'] <= 2014))
                fut_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & 
                                     (fut_ts['time.year'] <= 2099))
                
                if hist_data.time.size == 0 or fut_data.time.size == 0:
                    return None
                
                # MAM months
                mam_months = SEASONS['MAM']
                hist_mam = hist_data.sel(time=hist_data['time.month'].isin(mam_months))
                fut_mam = fut_data.sel(time=fut_data['time.month'].isin(mam_months))
                
                if hist_mam.time.size == 0 or fut_mam.time.size == 0:
                    return None
                
                hist_mean = float(hist_mam.mean(dim='time', skipna=True).item())
                fut_mean = float(fut_mam.mean(dim='time', skipna=True).item())
                
                if not np.isnan(hist_mean) and not np.isnan(fut_mean) and hist_mean != 0:
                    pct_change = ((fut_mean - hist_mean) / hist_mean) * 100.0
                    if not np.isnan(pct_change):
                        return pct_change
                
                return None
                
    except Exception as e:
        return None

def main():
    print("=== DJF Precipitation Change vs MAM SM Change ===\n")
    
    # Get list of models (check both main dir and subdirs)
    pr_files = (list(Path(CMIP6_DATA_DIR).glob('pr_Amon_*_historical*.nc')) + 
                list(Path(CMIP6_DATA_DIR).glob('*/pr_Amon_*_historical*.nc')))
    model_names = set()
    for f in pr_files:
        parts = f.name.split('_')
        if len(parts) >= 3:
            model_name = parts[2]
            model_names.add(model_name)
    
    model_names = sorted(model_names)
    print(f"Processing {len(model_names)} models...\n")
    
    # Collect data
    data = []
    for model_name in model_names:
        djf_precip_change = get_djf_precip_change(model_name)
        mam_sm_change = get_mam_sm_change(model_name)
        
        if djf_precip_change is not None and mam_sm_change is not None:
            data.append({
                'model': model_name,
                'djf_precip_change': djf_precip_change,
                'mam_sm_change': mam_sm_change
            })
            print(f"  ✓ {model_name}: DJF precip={djf_precip_change:.4f} mm/day, MAM SM={mam_sm_change:.2f}%")
    
    if not data:
        print("No data available")
        return
    
    df = pd.DataFrame(data)
    print(f"\nSuccessfully processed {len(df)} models\n")
    
    # Calculate correlation
    x_vals = df['djf_precip_change'].values
    y_vals = df['mam_sm_change'].values
    slope, intercept, r_val, p_val, std_err = stats.linregress(x_vals, y_vals)
    
    print(f"Correlation: R={r_val:.4f}, p={p_val:.4f}")
    print(f"Slope: {slope:.4f} %/(mm/day)")
    print(f"Intercept: {intercept:.4f} %")
    print(f"Standard error: {std_err:.4f}\n")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    ax.scatter(x_vals, y_vals, s=150, alpha=0.7, color='#1f77b4',
              edgecolors='black', linewidth=2, zorder=3)
    
    # Add model labels
    for _, row in df.iterrows():
        ax.annotate(row['model'], 
                   (row['djf_precip_change'], row['mam_sm_change']),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, alpha=0.7)
    
    # Regression line
    x_trend = np.linspace(x_vals.min(), x_vals.max(), 100)
    y_trend = slope * x_trend + intercept
    ax.plot(x_trend, y_trend, 'r--', linewidth=2.5, alpha=0.8, zorder=2,
           label=f'Linear fit: R={r_val:.3f}, p={p_val:.3f}')
    
    # Significance marker
    if p_val < 0.001:
        sig_text = "***"
    elif p_val < 0.01:
        sig_text = "**"
    elif p_val < 0.05:
        sig_text = "*"
    else:
        sig_text = "ns"
    
    # Labels and title
    ax.set_xlabel('DJF Precipitation Change (mm/day)', fontsize=13, fontweight='bold')
    ax.set_ylabel('MAM Soil Moisture Change (%)', fontsize=13, fontweight='bold')
    ax.set_title('Winter Precipitation Change vs Spring Soil Moisture Change\n(CMIP6 Models)', 
                fontsize=14, fontweight='bold', pad=15)
    
    # Add statistics text box
    stats_text = f'R = {r_val:.3f}\np = {p_val:.3f} {sig_text}\nn = {len(df)}'
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
           fontsize=11, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    ax.tick_params(labelsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    ax.legend(loc='best', fontsize=11, frameon=True)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, 'djf_precip_vs_mam_sm.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Figure saved to: {output_file}")
    print("\n=== Complete ===")

if __name__ == '__main__':
    main()

