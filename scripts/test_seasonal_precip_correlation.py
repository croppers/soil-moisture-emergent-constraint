#!/usr/bin/env python3
"""
Test figure: Seasonal precipitation change vs soil moisture change in CMIP6
Examines whether specific seasons show stronger correlations than annual mean.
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

# Regional bounds (same as other analyses)
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)  # -180 to 180 convention
REGION_LON_BOUNDS_360 = (245, 260)    # 0-360 convention

# Time periods (matching other analyses)
HIST_PERIOD = ('1980-01-01', '2014-12-31')
FUT_PERIOD = ('2070-01-01', '2099-12-31')

# Season definitions (month numbers)
SEASONS = {
    'DJF': [12, 1, 2],   # Dec, Jan, Feb
    'MAM': [3, 4, 5],    # Mar, Apr, May
    'JJA': [6, 7, 8],    # Jun, Jul, Aug
    'SON': [9, 10, 11]   # Sep, Oct, Nov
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
        
        # Convert longitude to -180 to 180 if needed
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

def calculate_seasonal_mean(data_array, season_months):
    """Calculate seasonal mean from monthly data."""
    # Group by month and select season months
    monthly_means = data_array.groupby('time.month').mean(dim='time', skipna=True)
    season_data = monthly_means.sel(month=season_months)
    return season_data.mean(dim='month', skipna=True)

def process_model_precipitation(model_name):
    """Process precipitation data for a single model and calculate seasonal changes."""
    model_path = Path(CMIP6_DATA_DIR)
    
    # Find files for this model
    hist_files = sorted(model_path.glob(f'pr_Amon_{model_name}_historical*.nc'))
    fut_files = sorted(model_path.glob(f'pr_Amon_{model_name}_ssp370*.nc'))
    
    if not hist_files or not fut_files:
        return None
    
    try:
        # Load and concatenate historical files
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
        hist_data = hist_data.sel(time=slice(HIST_PERIOD[0], HIST_PERIOD[1]))
        
        # Load and concatenate future files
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
        fut_data = fut_data.sel(time=slice(FUT_PERIOD[0], FUT_PERIOD[1]))
        
        # Calculate regional means
        hist_regional = get_regional_mean_series(hist_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        fut_regional = get_regional_mean_series(fut_data, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
        
        if hist_regional is None or fut_regional is None:
            return None
        
        # Calculate seasonal means and changes
        seasonal_changes = {}
        
        for season_name, season_months in SEASONS.items():
            # Historical seasonal mean
            hist_seasonal = hist_regional.sel(time=hist_regional['time.month'].isin(season_months))
            if hist_seasonal.time.size == 0:
                continue
            hist_mean = float(hist_seasonal.mean(dim='time', skipna=True).item())
            
            # Future seasonal mean
            fut_seasonal = fut_regional.sel(time=fut_regional['time.month'].isin(season_months))
            if fut_seasonal.time.size == 0:
                continue
            fut_mean = float(fut_seasonal.mean(dim='time', skipna=True).item())
            
            # Calculate change (mm/day)
            change = fut_mean - hist_mean
            seasonal_changes[season_name] = change
        
        return seasonal_changes
        
    except Exception as e:
        print(f"  Error processing {model_name}: {e}")
        return None

def get_sm_change_data():
    """Get soil moisture change data from timeseries files."""
    sm_data = {}
    
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    hist_models = set(str(m).upper() for m in ds_hist.model.values)
                    fut_models = set(str(m).upper() for m in ds_fut.model.values)
                    common_models = hist_models & fut_models
                    
                    for model_name in common_models:
                        try:
                            hist_model_name = [m for m in ds_hist.model.values if str(m).upper() == model_name][0]
                            fut_model_name = [m for m in ds_fut.model.values if str(m).upper() == model_name][0]
                            
                            hist_ts = ds_hist['regional_mean_sm'].sel(model=hist_model_name)
                            fut_ts = ds_fut['regional_mean_sm'].sel(model=fut_model_name)
                            
                            hist_data = hist_ts.sel(time=(hist_ts['time.year'] >= 1980) & 
                                                   (hist_ts['time.year'] <= 2014))
                            fut_data = fut_ts.sel(time=(fut_ts['time.year'] >= 2070) & 
                                                 (fut_ts['time.year'] <= 2099))
                            
                            if hist_data.time.size > 0 and fut_data.time.size > 0:
                                hist_mean = float(hist_data.mean(dim='time', skipna=True).item())
                                fut_mean = float(fut_data.mean(dim='time', skipna=True).item())
                                
                                if not np.isnan(hist_mean) and not np.isnan(fut_mean) and hist_mean != 0:
                                    pct_change = ((fut_mean - hist_mean) / hist_mean) * 100.0
                                    if not np.isnan(pct_change):
                                        sm_data[model_name] = pct_change
                        except:
                            continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    
    return sm_data

def main():
    print("=== Seasonal Precipitation Change vs SM Change Analysis ===\n")
    
    # Get SM change data
    print("Loading soil moisture change data...")
    sm_data = get_sm_change_data()
    print(f"  Found SM data for {len(sm_data)} models\n")
    
    # Get list of models from precipitation files
    pr_files = list(Path(CMIP6_DATA_DIR).glob('pr_Amon_*_historical*.nc'))
    model_names = set()
    for f in pr_files:
        parts = f.name.split('_')
        if len(parts) >= 3:
            model_name = parts[2]
            model_names.add(model_name)
    
    model_names = sorted(model_names)
    print(f"Processing precipitation data for {len(model_names)} models...\n")
    
    # Process each model
    all_data = []
    
    for model_name in model_names:
        # Check if we have SM data for this model
        model_key = model_name.upper()
        if model_key not in sm_data:
            continue
        
        sm_change = sm_data[model_key]
        seasonal_changes = process_model_precipitation(model_name)
        
        if seasonal_changes:
            row = {'model': model_name, 'sm_change': sm_change}
            row.update(seasonal_changes)
            all_data.append(row)
            print(f"  ✓ {model_name}: {len(seasonal_changes)} seasons")
    
    if not all_data:
        print("No data available for analysis")
        return
    
    df = pd.DataFrame(all_data)
    print(f"\nSuccessfully processed {len(df)} models\n")
    
    # Calculate correlations for each season
    print("=== Correlation Results ===\n")
    
    correlations = {}
    for season in SEASONS.keys():
        if season in df.columns:
            season_data = df[[season, 'sm_change']].dropna()
            if len(season_data) >= 2:
                x_vals = season_data[season].values
                y_vals = season_data['sm_change'].values
                slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
                correlations[season] = {
                    'r': r_val,
                    'p': p_val,
                    'n': len(season_data),
                    'data': season_data
                }
                print(f"{season}: R={r_val:.4f}, p={p_val:.4f}, n={len(season_data)}")
    
    # Also calculate annual correlation for comparison
    print("\nCalculating annual mean for comparison...")
    precip_trends_file = 'data/cmip6_precipitation_trends.csv'
    if os.path.exists(precip_trends_file):
        precip_df = pd.read_csv(precip_trends_file)
        precip_df['PR_Change_mm_day'] = precip_df['fut_precip_mmday'] - precip_df['hist_precip_mmday']
        
        annual_data = []
        for _, row in precip_df.iterrows():
            model_name = str(row['model']).upper()
            if model_name in sm_data:
                annual_data.append({
                    'model': row['model'],
                    'precip_change': row['PR_Change_mm_day'],
                    'sm_change': sm_data[model_name]
                })
        
        if annual_data:
            df_annual = pd.DataFrame(annual_data)
            df_annual = df_annual.dropna()
            if len(df_annual) >= 2:
                x_vals = df_annual['precip_change'].values
                y_vals = df_annual['sm_change'].values
                slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
                correlations['Annual'] = {
                    'r': r_val,
                    'p': p_val,
                    'n': len(df_annual),
                    'data': df_annual[['precip_change', 'sm_change']]
                }
                print(f"Annual: R={r_val:.4f}, p={p_val:.4f}, n={len(df_annual)}")
    
    # Create figure
    print("\nCreating figure...")
    
    # Determine layout: 2x3 (4 seasons + annual + summary)
    fig = plt.figure(figsize=(18, 10))
    
    # Create subplots
    axes = []
    for i in range(6):
        axes.append(plt.subplot(2, 3, i+1))
    
    # Plot each season
    season_order = ['DJF', 'MAM', 'JJA', 'SON', 'Annual']
    colors_season = {
        'DJF': '#1f77b4',  # Blue
        'MAM': '#2ca02c',  # Green
        'JJA': '#ff7f0e',  # Orange
        'SON': '#d62728',  # Red
        'Annual': '#9467bd'  # Purple
    }
    
    for idx, season in enumerate(season_order):
        ax = axes[idx]
        
        if season in correlations:
            corr_data = correlations[season]
            data = corr_data['data']
            
            if season == 'Annual':
                x_col = 'precip_change'
            else:
                x_col = season
            
            x_vals = data[x_col].values
            y_vals = data['sm_change'].values
            
            # Scatter plot
            ax.scatter(x_vals, y_vals, s=100, alpha=0.7, color=colors_season[season],
                      edgecolors='black', linewidth=1.5, zorder=3)
            
            # Regression line
            slope, intercept, r_val, p_val, _ = stats.linregress(x_vals, y_vals)
            x_trend = np.linspace(x_vals.min(), x_vals.max(), 100)
            y_trend = slope * x_trend + intercept
            ax.plot(x_trend, y_trend, color=colors_season[season], linestyle='--',
                   linewidth=2, alpha=0.8, zorder=2)
            
            # Labels and title
            ax.set_xlabel(f'{season} Precip. Change (mm/day)', fontsize=11)
            ax.set_ylabel('SM Change (%)', fontsize=11)
            
            # Add correlation info
            sig_text = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            title = f'{season}\nR={r_val:.3f}, p={p_val:.3f} {sig_text}'
            ax.set_title(title, fontsize=12, fontweight='bold')
            
            ax.tick_params(labelsize=9)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        else:
            ax.text(0.5, 0.5, f'No data for {season}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(season, fontsize=12)
    
    # Summary panel: Bar plot of correlations
    ax_summary = axes[5]
    
    seasons_plot = [s for s in season_order if s in correlations]
    r_values = [correlations[s]['r'] for s in seasons_plot]
    p_values = [correlations[s]['p'] for s in seasons_plot]
    colors_plot = [colors_season[s] for s in seasons_plot]
    
    bars = ax_summary.bar(seasons_plot, r_values, color=colors_plot, alpha=0.7, 
                         edgecolor='black', linewidth=1.5)
    
    # Add significance markers
    for i, (bar, p_val) in enumerate(zip(bars, p_values)):
        height = bar.get_height()
        sig_marker = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
        ax_summary.text(bar.get_x() + bar.get_width()/2., height + 0.02 if height >= 0 else height - 0.05,
                       sig_marker, ha='center', va='bottom' if height >= 0 else 'top', fontsize=10, fontweight='bold')
    
    ax_summary.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax_summary.set_ylabel('Correlation Coefficient (R)', fontsize=11)
    ax_summary.set_title('Correlation Summary', fontsize=12, fontweight='bold')
    ax_summary.tick_params(labelsize=9)
    ax_summary.spines['top'].set_visible(False)
    ax_summary.spines['right'].set_visible(False)
    ax_summary.grid(True, alpha=0.3, linestyle='--', linewidth=0.5, axis='y')
    ax_summary.set_ylim(-0.5, 0.5)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_DIR, 'test_seasonal_precip_correlation.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nFigure saved to: {output_file}")
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()

