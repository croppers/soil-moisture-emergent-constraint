#!/usr/bin/env python3
"""
Script to compute ERA5 snow seasonal amplitude and add to regional_metrics_snow.csv
"""

import os
import numpy as np
import pandas as pd
import xarray as xr

# Constants (same as compute_metrics_utils.py)
HIST_YEARS = (1980, 2014)
LAT_BOUNDS = (32, 45)
LON_BOUNDS_WUS = (-115, -100)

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

def compute_era5_snow_amplitude(data_dir='data'):
    """Compute snow seasonal amplitude for ERA5 data."""
    results = []
    domains = ['d01', 'd02']
    
    for dom in domains:
        # Set the appropriate filename based on domain
        if dom == 'd01':
            snow_file = os.path.join(data_dir, 'era5_wrf_data', 'era5_snow_monthly.nc')
        else:  # d02
            snow_file = os.path.join(data_dir, 'era5_wrf_data', 'era5_snow_monthly_d02.nc')
        
        if not os.path.exists(snow_file):
            print(f"Warning: ERA5 {dom} snow file not found: {snow_file}")
            continue
        
        try:
            with xr.open_dataset(snow_file, use_cftime=True) as ds:
                # Extract snow variable
                if 'snow' in ds.data_vars:
                    snow_data = ds['snow']
                else:
                    print(f"Warning: snow variable not found in {snow_file}")
                    continue
                
                # Calculate regional mean time series
                regional_ts = get_regional_mean_era5(snow_data, LAT_BOUNDS, LON_BOUNDS_WUS)
                
                if regional_ts is not None and 'time' in regional_ts.dims:
                    # Filter to historical period (1980-2014)
                    hist_data = regional_ts.sel(time=(regional_ts['time.year'] >= HIST_YEARS[0]) & 
                                                   (regional_ts['time.year'] <= HIST_YEARS[1]))
                    
                    if hist_data.time.size > 0 and not hist_data.isnull().all():
                        # Calculate seasonal climatology and amplitude
                        clim = hist_data.groupby('time.month').mean(dim='time', skipna=True)
                        if clim.notnull().any():
                            hist_amp = (clim.max(dim='month', skipna=True) - clim.min(dim='month', skipna=True)).item()
                            results.append({
                                'domain': dom,
                                'model': 'era5',
                                'hist_amplitude_swe': hist_amp
                            })
                            print(f"  ERA5 {dom} snow amplitude: {hist_amp:.4f}")
                        else:
                            print(f"Warning: Could not compute climatology for ERA5 {dom}")
                    else:
                        print(f"Warning: No valid ERA5 {dom} snow data in historical period")
                else:
                    print(f"Warning: Could not compute regional mean for ERA5 {dom} snow")
                    
        except Exception as e:
            print(f"Error processing ERA5 {dom} snow data: {e}")
    
    return results

def main():
    print("Computing ERA5 snow seasonal amplitudes...")
    
    # Compute ERA5 snow metrics
    era5_snow_metrics = compute_era5_snow_amplitude()
    
    if not era5_snow_metrics:
        print("No ERA5 snow metrics computed.")
        return
    
    # Load existing snow metrics CSV
    csv_file = 'data/timeseries_data/regional_metrics_snow.csv'
    if os.path.exists(csv_file):
        existing_df = pd.read_csv(csv_file)
        print(f"Loaded existing snow metrics with {len(existing_df)} entries")
        
        # Check if ERA5 entries already exist
        era5_exists = existing_df['model'].str.contains('era5', case=False, na=False).any()
        if era5_exists:
            print("ERA5 entries already exist in snow metrics. Removing old entries...")
            existing_df = existing_df[~existing_df['model'].str.contains('era5', case=False, na=False)]
    else:
        print("Snow metrics CSV not found. Creating new file...")
        existing_df = pd.DataFrame(columns=['domain', 'model', 'hist_amplitude_swe'])
    
    # Add ERA5 metrics
    era5_df = pd.DataFrame(era5_snow_metrics)
    updated_df = pd.concat([existing_df, era5_df], ignore_index=True)
    
    # Sort by domain then model
    updated_df = updated_df.sort_values(['domain', 'model']).reset_index(drop=True)
    
    # Save updated CSV
    updated_df.to_csv(csv_file, index=False)
    print(f"Updated snow metrics saved with {len(updated_df)} entries")
    print(f"ERA5 entries added: {len(era5_df)}")
    
    # Display ERA5 entries
    print("\nERA5 snow metrics added:")
    for _, row in era5_df.iterrows():
        print(f"  {row['domain']}, {row['model']}: {row['hist_amplitude_swe']:.4f}")

if __name__ == '__main__':
    main() 