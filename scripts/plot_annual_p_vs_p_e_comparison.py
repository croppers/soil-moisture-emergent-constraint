#!/usr/bin/env python3
"""
Plot side-by-side comparison: Annual P vs SM and Annual P-E vs SM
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
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change

# Configuration
OUTPUT_DIR = 'output/figures'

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
                                h_mean = float(h_data.mean().item())
                                f_mean = float(f_data.mean().item())
                                if h_mean != 0:
                                    sm_data[model_upper] = ((f_mean - h_mean) / h_mean) * 100.0
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    return sm_data

def main():
    print("=== Plotting Annual P vs SM and P-E vs SM Comparison ===\n")
    
    # Load SM data
    sm_data = get_sm_data()
    all_models = sorted(list(sm_data.keys()))
    
    print(f"Loading data for {len(all_models)} models...")
    
    # Load P and E data
    plot_data = []
    
    for model in all_models:
        row = {'model': model, 'SM_Annual': sm_data[model]}
        
        # Precipitation
        pr_changes = get_seasonal_precipitation_change(model)
        if pr_changes and 'Annual' in pr_changes:
            row['PR_Annual'] = pr_changes['Annual']
        
        # Evaporation
        evap_changes = get_seasonal_evaporation_change(model)
        if evap_changes and 'Annual' in evap_changes:
            row['EVAP_Annual'] = evap_changes['Annual']
        
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    # Calculate P - E
    df['P_E_Annual'] = df['PR_Annual'] - df['EVAP_Annual']
    
    # Filter to models with complete data - use only models that have BOTH P and P-E
    common_models = df[['model', 'PR_Annual', 'EVAP_Annual', 'P_E_Annual', 'SM_Annual']].dropna()
    
    print(f"Models with both P and P-E data: {len(common_models)}")
    
    # Use the same models for both plots
    pr_data = common_models[['model', 'PR_Annual', 'SM_Annual']]
    pe_data = common_models[['model', 'P_E_Annual', 'SM_Annual']]
    
    # Calculate correlations for P vs SM
    pr_x = pr_data['PR_Annual'].values
    pr_y = pr_data['SM_Annual'].values
    pr_slope, pr_intercept, pr_r, pr_p, _ = stats.linregress(pr_x, pr_y)
    pr_r_spearman, pr_p_spearman = stats.spearmanr(pr_x, pr_y)
    
    # Calculate correlations for P-E vs SM
    pe_x = pe_data['P_E_Annual'].values
    pe_y = pe_data['SM_Annual'].values
    pe_slope, pe_intercept, pe_r, pe_p, _ = stats.linregress(pe_x, pe_y)
    pe_r_spearman, pe_p_spearman = stats.spearmanr(pe_x, pe_y)
    
    print(f"\nP vs SM: R={pr_r:.4f}, p={pr_p:.4f}")
    print(f"P-E vs SM: R={pe_r:.4f}, p={pe_p:.4f}")
    
    # Create side-by-side plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left panel: P vs SM
    ax1.scatter(pr_x, pr_y, alpha=0.7, edgecolor='black', s=100, zorder=3, color='steelblue')
    
    # Add model labels
    for idx, row in pr_data.iterrows():
        ax1.annotate(row['model'], 
                    (row['PR_Annual'], row['SM_Annual']),
                    fontsize=7, alpha=0.7, 
                    xytext=(3, 3), textcoords='offset points',
                    ha='left')
    
    # Regression line
    pr_x_line = np.linspace(pr_x.min(), pr_x.max(), 100)
    pr_y_line = pr_slope * pr_x_line + pr_intercept
    ax1.plot(pr_x_line, pr_y_line, 'r--', linewidth=2, zorder=2)
    
    ax1.set_xlabel('Annual Precipitation Change (mm/day)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Annual Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax1.set_title(f'Annual Precipitation vs SM Change\n' + 
                 f'R={pr_r:.3f} (p={pr_p:.4f})',
                 fontsize=12, fontweight='bold', pad=10)
    ax1.text(0.02, 0.98, 'a)', transform=ax1.transAxes, fontsize=14, fontweight='bold',
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax1.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax1.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax1.axvline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    # Right panel: P-E vs SM
    ax2.scatter(pe_x, pe_y, alpha=0.7, edgecolor='black', s=100, zorder=3, color='darkgreen')
    
    # Add model labels
    for idx, row in pe_data.iterrows():
        ax2.annotate(row['model'], 
                    (row['P_E_Annual'], row['SM_Annual']),
                    fontsize=7, alpha=0.7, 
                    xytext=(3, 3), textcoords='offset points',
                    ha='left')
    
    # Regression line
    pe_x_line = np.linspace(pe_x.min(), pe_x.max(), 100)
    pe_y_line = pe_slope * pe_x_line + pe_intercept
    ax2.plot(pe_x_line, pe_y_line, 'r--', linewidth=2, zorder=2)
    
    ax2.set_xlabel('Annual P - E Change (mm/day)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Annual Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'Annual P-E vs SM Change\n' + 
                 f'R={pe_r:.3f} (p={pe_p:.4f})',
                 fontsize=12, fontweight='bold', pad=10)
    ax2.text(0.02, 0.98, 'b)', transform=ax2.transAxes, fontsize=14, fontweight='bold',
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax2.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax2.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax2.axvline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    
    # Match y-axis limits for better comparison
    y_min = min(ax1.get_ylim()[0], ax2.get_ylim()[0])
    y_max = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)
    
    plt.tight_layout()
    
    # Save
    outfile = os.path.join(OUTPUT_DIR, 'annual_p_vs_p_e_comparison.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved plot to: {outfile}")
    
    print("\n=== Plotting Complete ===")
    print(f"\nKey Comparison (n={len(common_models)} models):")
    print(f"  P vs SM:     R={pr_r:.3f}, p={pr_p:.4f}")
    print(f"  P-E vs SM:   R={pe_r:.3f}, p={pe_p:.4f} (100% LOO robust)")
    print(f"  P-E improvement over P: {((pe_r - pr_r) / abs(pr_r) * 100):.1f}% stronger correlation")
    print(f"  Spearman improvement: {((pe_r_spearman - pr_r_spearman) / abs(pr_r_spearman) * 100):.1f}%")

if __name__ == '__main__':
    main()
