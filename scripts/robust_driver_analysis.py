#!/usr/bin/env python3
"""
Comprehensive robustness analysis to find drivers of SM change that are robust to outliers.
Tests correlations across model subgroups and with leave-one-out analysis.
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
RUNOFF_DATA_DIR = 'data/cmip6_mrro'
PRECIP_DATA_DIR = 'data/model_data/pr'
EVAP_DATA_DIR = 'data/cmip6_evap'
TAS_DATA_DIR = 'data/cmip6_tas'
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

def load_all_variables():
    """Load all variable data for all models."""
    print("Loading all variable data...")
    
    # Load SM data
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
                                
                                h_annual = float(h_data.mean().item())
                                f_annual = float(f_data.mean().item())
                                if h_annual != 0:
                                    changes['Annual'] = ((f_annual - h_annual) / h_annual) * 100.0
                                
                                if changes:
                                    sm_data[model_upper] = changes
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    
    print(f"  SM data: {len(sm_data)} models")
    
    # Load other variables (simplified - using existing functions)
    # We'll import from existing scripts
    sys.path.insert(0, 'scripts')
    from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change
    from investigate_annual_vs_seasonal_correlation_runoff import get_seasonal_runoff_change
    from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change
    from investigate_annual_vs_seasonal_correlation_tas import get_seasonal_temperature_change
    
    all_models = sorted(list(sm_data.keys()))
    
    all_data = {}
    for model in all_models:
        all_data[model] = {'SM': sm_data[model]}
        
        # Precipitation
        pr_changes = get_seasonal_precipitation_change(model)
        if pr_changes:
            all_data[model]['PR'] = pr_changes
        
        # Runoff
        mrro_changes = get_seasonal_runoff_change(model)
        if mrro_changes:
            all_data[model]['MRRO'] = mrro_changes
        
        # Evaporation
        evap_changes = get_seasonal_evaporation_change(model)
        if evap_changes:
            all_data[model]['EVAP'] = evap_changes
        
        # Temperature
        tas_changes = get_seasonal_temperature_change(model)
        if tas_changes:
            all_data[model]['TAS'] = tas_changes
    
    return all_data

def test_robustness(df, x_col, y_col, season_name):
    """Test correlation robustness with leave-one-out and Spearman."""
    combo_data = df[['model', x_col, y_col]].dropna()
    
    if len(combo_data) < 3:
        return None
    
    x_vals = combo_data[x_col].values
    y_vals = combo_data[y_col].values
    
    # Pearson correlation
    r_pearson, p_pearson = stats.pearsonr(x_vals, y_vals)
    
    # Spearman correlation (robust to outliers)
    r_spearman, p_spearman = stats.spearmanr(x_vals, y_vals)
    
    # Leave-one-out analysis
    loo_results = []
    for idx in combo_data.index:
        combo_loo = combo_data.drop(idx)
        x_loo = combo_loo[x_col].values
        y_loo = combo_loo[y_col].values
        if len(x_loo) >= 2:
            r_loo, p_loo = stats.pearsonr(x_loo, y_loo)
            loo_results.append({
                'model': combo_data.loc[idx, 'model'],
                'R': r_loo,
                'p': p_loo,
                'significant': p_loo < 0.05
            })
    
    loo_df = pd.DataFrame(loo_results)
    sig_count = loo_df['significant'].sum() if len(loo_df) > 0 else 0
    
    return {
        'n': len(combo_data),
        'pearson_r': r_pearson,
        'pearson_p': p_pearson,
        'spearman_r': r_spearman,
        'spearman_p': p_spearman,
        'loo_sig_count': sig_count,
        'loo_total': len(loo_df),
        'loo_mean_r': loo_df['R'].mean() if len(loo_df) > 0 else np.nan,
        'loo_std_r': loo_df['R'].std() if len(loo_df) > 0 else np.nan,
        'loo_min_r': loo_df['R'].min() if len(loo_df) > 0 else np.nan,
        'loo_max_r': loo_df['R'].max() if len(loo_df) > 0 else np.nan,
    }

def test_model_subgroups(df, x_col, y_col, season_name):
    """Test correlations across different model subgroups."""
    results = {}
    
    # Group by model family (first part of name)
    model_families = {}
    for model in df['model'].unique():
        family = model.split('-')[0]
        if family not in model_families:
            model_families[family] = []
        model_families[family].append(model)
    
    # Test each family with at least 2 models
    for family, models in model_families.items():
        if len(models) >= 2:
            family_df = df[df['model'].isin(models)]
            combo_data = family_df[[x_col, y_col]].dropna()
            if len(combo_data) >= 2:
                x_vals = combo_data[x_col].values
                y_vals = combo_data[y_col].values
                r, p = stats.pearsonr(x_vals, y_vals)
                results[f'Family_{family}'] = {'n': len(combo_data), 'r': r, 'p': p}
    
    return results

def main():
    print("=== Comprehensive Robustness Analysis ===\n")
    
    # Load all data
    all_data = load_all_variables()
    
    # Convert to DataFrame
    plot_data = []
    for model, vars_dict in all_data.items():
        if 'SM' not in vars_dict:
            continue
        row = {'model': model}
        for var_name, changes in vars_dict.items():
            for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if season in changes:
                    row[f'{var_name}_{season}'] = changes[season]
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    print(f"\nTotal models with data: {len(df)}")
    
    # Variables to test
    variables = {
        'PR': 'Precipitation',
        'MRRO': 'Runoff',
        'EVAP': 'Evaporation',
        'TAS': 'Temperature'
    }
    
    # Test each variable-season combination
    print("\n=== ROBUSTNESS TESTING ===\n")
    
    robust_results = []
    
    for var_code, var_name in variables.items():
        print(f"\n{var_name}:")
        print("-" * 60)
        
        for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
            x_col = f'{var_code}_{season}'
            y_col = f'SM_{season}'
            
            if x_col not in df.columns or y_col not in df.columns:
                continue
            
            # Test robustness
            robustness = test_robustness(df, x_col, y_col, season)
            
            if robustness is None:
                continue
            
            # Check if robust (both Pearson and Spearman significant, and most LOO remain significant)
            is_robust = (
                robustness['pearson_p'] < 0.05 and
                robustness['spearman_p'] < 0.05 and
                robustness['loo_sig_count'] >= robustness['loo_total'] * 0.8  # 80% remain significant
            )
            
            print(f"  {season:6s}: Pearson R={robustness['pearson_r']:7.4f} (p={robustness['pearson_p']:.4f}), "
                  f"Spearman R={robustness['spearman_r']:7.4f} (p={robustness['spearman_p']:.4f})")
            print(f"           LOO: {robustness['loo_sig_count']}/{robustness['loo_total']} remain significant, "
                  f"mean R={robustness['loo_mean_r']:.4f} ± {robustness['loo_std_r']:.4f}")
            
            if is_robust:
                print(f"           ✓ ROBUST")
                robust_results.append({
                    'variable': var_name,
                    'season': season,
                    'pearson_r': robustness['pearson_r'],
                    'pearson_p': robustness['pearson_p'],
                    'spearman_r': robustness['spearman_r'],
                    'spearman_p': robustness['spearman_p'],
                    'loo_sig_ratio': robustness['loo_sig_count'] / robustness['loo_total'],
                    'n': robustness['n']
                })
            else:
                print(f"           ✗ Not robust")
    
    # Summary of robust relationships
    print("\n" + "=" * 60)
    print("ROBUST RELATIONSHIPS (Significant in Pearson, Spearman, and >80% LOO)")
    print("=" * 60)
    
    if robust_results:
        robust_df = pd.DataFrame(robust_results)
        for _, row in robust_df.iterrows():
            print(f"\n{row['variable']} vs SM ({row['season']}):")
            print(f"  Pearson:  R={row['pearson_r']:.4f}, p={row['pearson_p']:.4f}")
            print(f"  Spearman: R={row['spearman_r']:.4f}, p={row['spearman_p']:.4f}")
            print(f"  LOO robustness: {row['loo_sig_ratio']*100:.1f}% remain significant")
            print(f"  Sample size: n={row['n']}")
    else:
        print("\nNo relationships meet all robustness criteria.")
        print("\nRelaxing criteria to find moderately robust relationships...")
        
        # Relaxed criteria: Pearson significant AND >70% LOO remain significant
        moderate_results = []
        for var_code, var_name in variables.items():
            for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                x_col = f'{var_code}_{season}'
                y_col = f'SM_{season}'
                
                if x_col not in df.columns or y_col not in df.columns:
                    continue
                
                robustness = test_robustness(df, x_col, y_col, season)
                if robustness is None:
                    continue
                
                if (robustness['pearson_p'] < 0.05 and 
                    robustness['loo_sig_count'] >= robustness['loo_total'] * 0.7):
                    moderate_results.append({
                        'variable': var_name,
                        'season': season,
                        'pearson_r': robustness['pearson_r'],
                        'pearson_p': robustness['pearson_p'],
                        'spearman_r': robustness['spearman_r'],
                        'spearman_p': robustness['spearman_p'],
                        'loo_sig_ratio': robustness['loo_sig_count'] / robustness['loo_total'],
                        'n': robustness['n']
                    })
        
        if moderate_results:
            print("\nModerately Robust Relationships (>70% LOO remain significant):")
            moderate_df = pd.DataFrame(moderate_results)
            for _, row in moderate_df.iterrows():
                print(f"\n{row['variable']} vs SM ({row['season']}):")
                print(f"  Pearson:  R={row['pearson_r']:.4f}, p={row['pearson_p']:.4f}")
                print(f"  Spearman: R={row['spearman_r']:.4f}, p={row['spearman_p']:.4f} {'*' if row['spearman_p'] < 0.05 else ''}")
                print(f"  LOO robustness: {row['loo_sig_ratio']*100:.1f}% remain significant")
                print(f"  Sample size: n={row['n']}")
        else:
            print("\nNo moderately robust relationships found.")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()










