#!/usr/bin/env python3
"""
Shared utility functions for computing regional metrics from first principles.
All scripts should use these functions instead of relying on pre-computed CSV files.
"""

import os
import numpy as np
import pandas as pd
import xarray as xr
from collections import defaultdict

# Constants (same as compute_regional_metrics.py)
HIST_YEARS = (1980, 2014)
FUT_YEARS = (2070, 2099)
LAT_BOUNDS = (32, 45)
LON_BOUNDS_WUS = (-115, -100)

def compute_all_regional_metrics(data_dir='data'):
    """
    Compute regional metrics for all ensembles (CMIP6, WUS-D3) from first principles.
    Returns a pandas DataFrame with the same structure as regional_metrics.csv
    """
    print("Computing all regional metrics from first principles...")
    
    # Dictionary to store results temporarily
    raw_metrics = defaultdict(lambda: defaultdict(lambda: {'hist_amps': [], 'hist_means': [], 'fut_means': []}))
    
    # Process CMIP6 ensemble
    cmip6_metrics = compute_cmip6_metrics(data_dir)
    for model, metrics in cmip6_metrics.items():
        raw_metrics['cmip6'][model]['hist_amps'].append(metrics['hist_amplitude'])
        raw_metrics['cmip6'][model]['hist_means'].append(metrics.get('hist_mean', np.nan))
        raw_metrics['cmip6'][model]['fut_means'].append(metrics.get('fut_mean', np.nan))
    
    # Process WUS-D3 ensembles
    wus_metrics = compute_wus_d3_metrics(data_dir)
    for ensemble_key, models in wus_metrics.items():
        for model, metrics in models.items():
            raw_metrics[ensemble_key][model]['hist_amps'].append(metrics['hist_amplitude'])
            raw_metrics[ensemble_key][model]['hist_means'].append(metrics.get('hist_mean', np.nan))
            raw_metrics[ensemble_key][model]['fut_means'].append(metrics.get('fut_mean', np.nan))
    
    # Process ERA5 ensemble  
    era5_metrics = compute_era5_metrics(data_dir)
    for ensemble_key, models in era5_metrics.items():
        for model, metrics in models.items():
            raw_metrics[ensemble_key][model]['hist_amps'].append(metrics['hist_amplitude'])
            raw_metrics[ensemble_key][model]['hist_means'].append(metrics.get('hist_mean', np.nan))
            raw_metrics[ensemble_key][model]['fut_means'].append(metrics.get('fut_mean', np.nan))
    
    # Convert to DataFrame format matching regional_metrics.csv
    final_metrics = []
    for ensemble, models_data in raw_metrics.items():
        for model, metrics_data in models_data.items():
            avg_hist_amp = np.nanmean(metrics_data['hist_amps']) if metrics_data['hist_amps'] else np.nan
            avg_hist_mean = np.nanmean(metrics_data['hist_means']) if metrics_data['hist_means'] else np.nan
            avg_fut_mean = np.nanmean(metrics_data['fut_means']) if metrics_data['fut_means'] else np.nan
            
            if not np.isnan(avg_hist_mean) and not np.isnan(avg_fut_mean) and avg_hist_mean != 0:
                pct_change = ((avg_fut_mean - avg_hist_mean) / avg_hist_mean) * 100.0
            else:
                pct_change = np.nan
            
            final_metrics.append({
                'ensemble': ensemble,
                'model': model,
                'hist_amplitude': avg_hist_amp,
                'pct_change': pct_change
            })
    
    return pd.DataFrame(final_metrics)

def compute_cmip6_metrics(data_dir='data'):
    """
    Compute regional metrics for CMIP6 models using processed time series files.
    Returns dict with model names as keys and metrics as values.
    """
    hist_file = os.path.join(data_dir, 'timeseries_data', 'cmip6', 'regional_timeseries_1x1deg_historical.nc')
    fut_file = os.path.join(data_dir, 'timeseries_data', 'cmip6', 'regional_timeseries_1x1deg_future.nc')
    
    if not os.path.exists(hist_file) or not os.path.exists(fut_file):
        print(f"Warning: CMIP6 time series files not found")
        return {}
    
    # Dictionary to store results
    raw_metrics = defaultdict(lambda: {'hist_amps': [], 'hist_means': [], 'fut_means': []})
    
    try:
        # Process historical data
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            for model_name in ds_hist.model.values:
                model_str = str(model_name)
                
                # Extract model time series
                model_ts = ds_hist['regional_mean_sm'].sel(model=model_name)
                
                # Filter to historical period (1980-2014)
                hist_data = model_ts.sel(time=(model_ts['time.year'] >= HIST_YEARS[0]) & 
                                             (model_ts['time.year'] <= HIST_YEARS[1]))
                
                if hist_data.time.size > 0 and not hist_data.isnull().all():
                    # Calculate historical mean
                    h_mean = hist_data.mean(dim='time', skipna=True).item()
                    raw_metrics[model_str]['hist_means'].append(h_mean)
                    
                    # Calculate seasonal climatology and amplitude
                    clim = hist_data.groupby('time.month').mean(dim='time', skipna=True)
                    if clim.notnull().any():
                        h_amp = (clim.max(dim='month', skipna=True) - clim.min(dim='month', skipna=True)).item()
                        raw_metrics[model_str]['hist_amps'].append(h_amp)
                    else:
                        raw_metrics[model_str]['hist_amps'].append(np.nan)
                else:
                    raw_metrics[model_str]['hist_means'].append(np.nan)
                    raw_metrics[model_str]['hist_amps'].append(np.nan)
        
        # Process future data
        with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
            for model_name in ds_fut.model.values:
                model_str = str(model_name)
                
                # Extract model time series
                model_ts = ds_fut['regional_mean_sm'].sel(model=model_name)
                
                # Filter to future period (2070-2099)
                fut_data = model_ts.sel(time=(model_ts['time.year'] >= FUT_YEARS[0]) & 
                                            (model_ts['time.year'] <= FUT_YEARS[1]))
                
                if fut_data.time.size > 0 and not fut_data.isnull().all():
                    # Calculate future mean
                    f_mean = fut_data.mean(dim='time', skipna=True).item()
                    raw_metrics[model_str]['fut_means'].append(f_mean)
                else:
                    raw_metrics[model_str]['fut_means'].append(np.nan)
                    
    except Exception as e:
        print(f"Error processing CMIP6 time series files: {e}")
        return {}

    # Consolidate metrics and calculate percentage change
    final_metrics = {}
    for model, metrics_data in raw_metrics.items():
        if not metrics_data['hist_amps'] and not metrics_data['hist_means'] and not metrics_data['fut_means']:
            continue
        
        avg_hist_amp = np.nanmean(metrics_data['hist_amps']) if metrics_data['hist_amps'] else np.nan
        avg_hist_mean = np.nanmean(metrics_data['hist_means']) if metrics_data['hist_means'] else np.nan
        avg_fut_mean = np.nanmean(metrics_data['fut_means']) if metrics_data['fut_means'] else np.nan
        
        if not np.isnan(avg_hist_mean) and not np.isnan(avg_fut_mean) and avg_hist_mean != 0:
            pct_change = ((avg_fut_mean - avg_hist_mean) / avg_hist_mean) * 100.0
        else:
            pct_change = np.nan
            
        final_metrics[model] = {
            'hist_amplitude': avg_hist_amp,
            'hist_mean': avg_hist_mean,
            'fut_mean': avg_fut_mean,
            'pct_change': pct_change
        }
    
    return final_metrics

def compute_wus_d3_metrics(data_dir='data'):
    """
    Compute regional metrics for WUS-D3 models using processed time series files.
    Returns dict with ensemble keys ('wus_d01', 'wus_d02') and model metrics.
    """
    results = {}
    domains = ['d01', 'd02']
    
    for dom in domains:
        ensemble_key = f'wus_{dom}'
        results[ensemble_key] = {}
        
        # Process historical data
        hist_file = os.path.join(data_dir, 'timeseries_data', 'wus_d3', f'regional_timeseries_{dom}_historical.nc')
        fut_file = os.path.join(data_dir, 'timeseries_data', 'wus_d3', f'regional_timeseries_{dom}_future.nc')
        
        if not os.path.exists(hist_file) or not os.path.exists(fut_file):
            print(f"Warning: WUS-D3 {dom} time series files not found")
            continue
        
        raw_metrics = defaultdict(lambda: {'hist_amps': [], 'hist_means': [], 'fut_means': []})
        
        try:
            # Process historical data
            with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
                for model_name in ds_hist.model.values:
                    model_str = str(model_name)
                    
                    # Extract model time series
                    model_ts = ds_hist['regional_mean_sm'].sel(model=model_name)
                    
                    # Filter to historical period
                    hist_data = model_ts.sel(time=(model_ts['time.year'] >= HIST_YEARS[0]) & 
                                                 (model_ts['time.year'] <= HIST_YEARS[1]))
                    
                    if hist_data.time.size > 0 and not hist_data.isnull().all():
                        h_mean = hist_data.mean(dim='time', skipna=True).item()
                        raw_metrics[model_str]['hist_means'].append(h_mean)
                        
                        clim = hist_data.groupby('time.month').mean(dim='time', skipna=True)
                        if clim.notnull().any():
                            h_amp = (clim.max(dim='month', skipna=True) - clim.min(dim='month', skipna=True)).item()
                            raw_metrics[model_str]['hist_amps'].append(h_amp)
                        else:
                            raw_metrics[model_str]['hist_amps'].append(np.nan)
                    else:
                        raw_metrics[model_str]['hist_means'].append(np.nan)
                        raw_metrics[model_str]['hist_amps'].append(np.nan)
            
            # Process future data
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                for model_name in ds_fut.model.values:
                    model_str = str(model_name)
                    
                    # Extract model time series
                    model_ts = ds_fut['regional_mean_sm'].sel(model=model_name)
                    
                    # Filter to future period
                    fut_data = model_ts.sel(time=(model_ts['time.year'] >= FUT_YEARS[0]) & 
                                                (model_ts['time.year'] <= FUT_YEARS[1]))
                    
                    if fut_data.time.size > 0 and not fut_data.isnull().all():
                        f_mean = fut_data.mean(dim='time', skipna=True).item()
                        raw_metrics[model_str]['fut_means'].append(f_mean)
                    else:
                        raw_metrics[model_str]['fut_means'].append(np.nan)
            
            # Consolidate metrics for this domain
            for model, metrics_data in raw_metrics.items():
                if not metrics_data['hist_amps'] and not metrics_data['hist_means'] and not metrics_data['fut_means']:
                    continue
                
                avg_hist_amp = np.nanmean(metrics_data['hist_amps']) if metrics_data['hist_amps'] else np.nan
                avg_hist_mean = np.nanmean(metrics_data['hist_means']) if metrics_data['hist_means'] else np.nan
                avg_fut_mean = np.nanmean(metrics_data['fut_means']) if metrics_data['fut_means'] else np.nan
                
                if not np.isnan(avg_hist_mean) and not np.isnan(avg_fut_mean) and avg_hist_mean != 0:
                    pct_change = ((avg_fut_mean - avg_hist_mean) / avg_hist_mean) * 100.0
                else:
                    pct_change = np.nan
                    
                results[ensemble_key][model] = {
                    'hist_amplitude': avg_hist_amp,
                    'hist_mean': avg_hist_mean,
                    'fut_mean': avg_fut_mean,
                    'pct_change': pct_change
                }
                
        except Exception as e:
            print(f"Error processing WUS-D3 {dom} time series files: {e}")
    
    return results

def get_regional_mean_era5(data_array, lat_bounds, lon_bounds_180):
    """Calculate regional mean time series from ERA5 gridded data."""
    lat_data = data_array.coords['lat'].values
    lon_data = data_array.coords['lon'].values
    
    # Convert longitude to -180 to 180 if needed
    lon_data = ((lon_data + 180) % 360) - 180
    
    # Create mask for the region
    mask = (
        (lat_data >= lat_bounds[0]) & (lat_data <= lat_bounds[1]) &
        (lon_data >= lon_bounds_180[0]) & (lon_data <= lon_bounds_180[1])
    )
    
    # Apply mask and compute spatial mean
    masked_data = data_array.where(mask)
    return masked_data.mean(dim=['lat2d', 'lon2d'], skipna=True)

def compute_era5_metrics(data_dir='data'):
    """
    Compute regional metrics for ERA5 data using monthly NetCDF files.
    Returns dict with ensemble keys ('era5_d01', 'era5_d02') and model metrics.
    """
    results = {}
    domains = ['d01', 'd02']  # Process both d01 and d02 domains
    
    for dom in domains:
        ensemble_key = f'era5_{dom}'
        results[ensemble_key] = {}
        
        # Set the appropriate filename based on domain
        if dom == 'd01':
            soil_file = os.path.join(data_dir, 'era5_wrf_data', 'era5_soil_m_monthly.nc')
        else:  # d02
            soil_file = os.path.join(data_dir, 'era5_wrf_data', 'era5_soil_m_monthly_d02.nc')
        
        if not os.path.exists(soil_file):
            print(f"Warning: ERA5 {dom} soil moisture file not found: {soil_file}")
            continue
        
        try:
            with xr.open_dataset(soil_file, use_cftime=True, engine='h5netcdf') as ds:
                # Extract soil moisture variable
                if 'soil_m' in ds.data_vars:
                    soil_data = ds['soil_m']
                    # Convert from m³/m³ to percentage (multiply by 100)
                    soil_data = soil_data * 100.0
                else:
                    print(f"Warning: soil_m variable not found in {soil_file}")
                    continue
                
                # Calculate regional mean time series
                regional_ts = get_regional_mean_era5(soil_data, LAT_BOUNDS, LON_BOUNDS_WUS)
                
                if regional_ts is not None and 'time' in regional_ts.dims:
                    # Filter to historical period (1980-2014)
                    hist_data = regional_ts.sel(time=(regional_ts['time.year'] >= HIST_YEARS[0]) & 
                                                   (regional_ts['time.year'] <= HIST_YEARS[1]))
                    
                    if hist_data.time.size > 0 and not hist_data.isnull().all():
                        # Calculate historical mean
                        hist_mean = hist_data.mean(dim='time', skipna=True).item()
                        
                        # Calculate seasonal climatology and amplitude
                        clim = hist_data.groupby('time.month').mean(dim='time', skipna=True)
                        if clim.notnull().any():
                            hist_amp = (clim.max(dim='month', skipna=True) - clim.min(dim='month', skipna=True)).item()
                        else:
                            hist_amp = np.nan
                        
                        # ERA5 only has historical data, so fut_mean is NaN
                        results[ensemble_key]['era5'] = {
                            'hist_amplitude': hist_amp,
                            'hist_mean': hist_mean,
                            'fut_mean': np.nan,  # ERA5 doesn't have future projections
                            'pct_change': np.nan  # Can't calculate without future data
                        }
                        
                        print(f"  ERA5 {dom}: hist_amp={hist_amp:.2f}, hist_mean={hist_mean:.2f}")
                    else:
                        print(f"Warning: No valid ERA5 {dom} data in historical period")
                else:
                    print(f"Warning: Could not compute regional mean for ERA5 {dom}")
                    
        except Exception as e:
            print(f"Error processing ERA5 {dom} data: {e}")
    
    return results 