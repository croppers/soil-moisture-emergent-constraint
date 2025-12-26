#!/usr/bin/env python3
"""
Extended robustness analysis - testing derived variables and combinations.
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

# Import existing functions
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change
from investigate_annual_vs_seasonal_correlation_runoff import get_seasonal_runoff_change
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change
from investigate_annual_vs_seasonal_correlation_tas import get_seasonal_temperature_change

# Configuration
OUTPUT_DIR = 'output/figures'

# Season definitions
SEASONS = {
    'DJF': [12, 1, 2],
    'MAM': [3, 4, 5],
    'JJA': [6, 7, 8],
    'SON': [9, 10, 11]
}

def get_sm_data():
    """Get SM change data."""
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
    return sm_data

def test_robustness(df, x_col, y_col):
    """Test correlation robustness with leave-one-out and Spearman."""
    combo_data = df[['model', x_col, y_col]].dropna()
    
    if len(combo_data) < 3:
        return None
    
    x_vals = combo_data[x_col].values
    y_vals = combo_data[y_col].values
    
    # Pearson correlation
    r_pearson, p_pearson = stats.pearsonr(x_vals, y_vals)
    
    # Spearman correlation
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
        'loo_sig_ratio': sig_count / len(loo_df) if len(loo_df) > 0 else 0,
        'loo_mean_r': loo_df['R'].mean() if len(loo_df) > 0 else np.nan,
        'loo_std_r': loo_df['R'].std() if len(loo_df) > 0 else np.nan,
    }

def main():
    print("=== Extended Robustness Analysis: Derived Variables ===\n")
    
    # Load SM data
    sm_data = get_sm_data()
    all_models = sorted(list(sm_data.keys()))
    
    # Load all variables
    print("Loading variable data...")
    plot_data = []
    
    for model in all_models:
        row = {'model': model, **{f'SM_{s}': sm_data[model].get(s) for s in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']}}
        
        # Precipitation
        pr_changes = get_seasonal_precipitation_change(model)
        if pr_changes:
            for s in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if s in pr_changes:
                    row[f'PR_{s}'] = pr_changes[s]
        
        # Evaporation
        evap_changes = get_seasonal_evaporation_change(model)
        if evap_changes:
            for s in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if s in evap_changes:
                    row[f'EVAP_{s}'] = evap_changes[s]
        
        # Temperature
        tas_changes = get_seasonal_temperature_change(model)
        if tas_changes:
            for s in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if s in tas_changes:
                    row[f'TAS_{s}'] = tas_changes[s]
        
        # Runoff
        mrro_changes = get_seasonal_runoff_change(model)
        if mrro_changes:
            for s in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                if s in mrro_changes:
                    row[f'MRRO_{s}'] = mrro_changes[s]
        
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    # Calculate derived variables
    print("Calculating derived variables...")
    
    # P - E (Precipitation minus Evaporation) - water availability
    for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
        pr_col = f'PR_{season}'
        evap_col = f'EVAP_{season}'
        if pr_col in df.columns and evap_col in df.columns:
            df[f'P_E_{season}'] = df[pr_col] - df[evap_col]
    
    # P / E (Precipitation divided by Evaporation) - aridity index
    for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
        pr_col = f'PR_{season}'
        evap_col = f'EVAP_{season}'
        if pr_col in df.columns and evap_col in df.columns:
            # Avoid division by zero
            df[f'P_div_E_{season}'] = np.where(df[evap_col] != 0, 
                                               df[pr_col] / df[evap_col], 
                                               np.nan)
    
    # MRRO / PR (Runoff ratio)
    for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
        mrro_col = f'MRRO_{season}'
        pr_col = f'PR_{season}'
        if mrro_col in df.columns and pr_col in df.columns:
            df[f'MRRO_div_PR_{season}'] = np.where(df[pr_col] != 0,
                                                   df[mrro_col] / df[pr_col],
                                                   np.nan)
    
    # TAS * EVAP (Temperature-Evaporation interaction)
    for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
        tas_col = f'TAS_{season}'
        evap_col = f'EVAP_{season}'
        if tas_col in df.columns and evap_col in df.columns:
            df[f'TAS_times_EVAP_{season}'] = df[tas_col] * df[evap_col]
    
    print(f"Total models: {len(df)}\n")
    
    # Test derived variables
    print("=== Testing Derived Variables ===\n")
    
    derived_vars = {
        'P_E': 'P - E (Water Availability)',
        'P_div_E': 'P / E (Aridity Index)',
        'MRRO_div_PR': 'Runoff Ratio',
        'TAS_times_EVAP': 'T × E (Temperature-Evaporation)'
    }
    
    robust_results = []
    
    for var_code, var_name in derived_vars.items():
        print(f"{var_name}:")
        print("-" * 60)
        
        for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
            x_col = f'{var_code}_{season}'
            y_col = f'SM_{season}'
            
            if x_col not in df.columns or y_col not in df.columns:
                continue
            
            robustness = test_robustness(df, x_col, y_col)
            
            if robustness is None:
                continue
            
            # Robust if: Pearson significant AND Spearman significant AND >80% LOO remain significant
            is_robust = (
                robustness['pearson_p'] < 0.05 and
                robustness['spearman_p'] < 0.05 and
                robustness['loo_sig_ratio'] >= 0.8
            )
            
            print(f"  {season:6s}: Pearson R={robustness['pearson_r']:7.4f} (p={robustness['pearson_p']:.4f}), "
                  f"Spearman R={robustness['spearman_r']:7.4f} (p={robustness['spearman_p']:.4f})")
            print(f"           LOO: {robustness['loo_sig_count']}/{robustness['loo_total']} ({robustness['loo_sig_ratio']*100:.1f}%) remain significant")
            
            if is_robust:
                print(f"           ✓ ROBUST")
                robust_results.append({
                    'variable': var_name,
                    'season': season,
                    'pearson_r': robustness['pearson_r'],
                    'pearson_p': robustness['pearson_p'],
                    'spearman_r': robustness['spearman_r'],
                    'spearman_p': robustness['spearman_p'],
                    'loo_sig_ratio': robustness['loo_sig_ratio'],
                    'n': robustness['n']
                })
            elif robustness['pearson_p'] < 0.05:
                print(f"           ✗ Not robust (Spearman p={robustness['spearman_p']:.4f} or LOO={robustness['loo_sig_ratio']*100:.1f}%)")
    
    # Summary
    print("\n" + "=" * 60)
    print("ROBUST DERIVED VARIABLE RELATIONSHIPS")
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
        print("\nNo derived variable relationships meet strict robustness criteria.")
        print("\nChecking for moderately robust relationships (>70% LOO)...")
        
        moderate_results = []
        for var_code, var_name in derived_vars.items():
            for season in ['DJF', 'MAM', 'JJA', 'SON', 'Annual']:
                x_col = f'{var_code}_{season}'
                y_col = f'SM_{season}'
                
                if x_col not in df.columns or y_col not in df.columns:
                    continue
                
                robustness = test_robustness(df, x_col, y_col)
                if robustness is None:
                    continue
                
                if (robustness['pearson_p'] < 0.05 and 
                    robustness['loo_sig_ratio'] >= 0.7):
                    moderate_results.append({
                        'variable': var_name,
                        'season': season,
                        'pearson_r': robustness['pearson_r'],
                        'pearson_p': robustness['pearson_p'],
                        'spearman_r': robustness['spearman_r'],
                        'spearman_p': robustness['spearman_p'],
                        'loo_sig_ratio': robustness['loo_sig_ratio'],
                        'n': robustness['n']
                    })
        
        if moderate_results:
            moderate_df = pd.DataFrame(moderate_results)
            for _, row in moderate_df.iterrows():
                print(f"\n{row['variable']} vs SM ({row['season']}):")
                print(f"  Pearson:  R={row['pearson_r']:.4f}, p={row['pearson_p']:.4f}")
                print(f"  Spearman: R={row['spearman_r']:.4f}, p={row['spearman_p']:.4f} {'*' if row['spearman_p'] < 0.05 else ''}")
                print(f"  LOO robustness: {row['loo_sig_ratio']*100:.1f}% remain significant")
        else:
            print("\nNo moderately robust derived variable relationships found.")
    
    print("\n=== Analysis Complete ===")

if __name__ == '__main__':
    main()










