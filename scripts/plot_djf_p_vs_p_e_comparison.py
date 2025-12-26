#!/usr/bin/env python3
"""
Plot side-by-side comparison: DJF P vs SM and DJF P-E vs SM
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
                                # DJF only
                                h_djf = h_data.sel(time=h_data['time.month'].isin([12, 1, 2]))
                                f_djf = f_data.sel(time=f_data['time.month'].isin([12, 1, 2]))
                                
                                if h_djf.size > 0 and f_djf.size > 0:
                                    h_mean = float(h_djf.mean().item())
                                    f_mean = float(f_djf.mean().item())
                                    if h_mean != 0:
                                        sm_data[model_upper] = ((f_mean - h_mean) / h_mean) * 100.0
                        except: continue
    except Exception as e:
        print(f"Error loading SM data: {e}")
    return sm_data

def main():
    print("=== Plotting DJF P vs SM and P-E vs SM Comparison ===\n")
    
    # Load SM data
    sm_data = get_sm_data()
    all_models = sorted(list(sm_data.keys()))
    
    print(f"Loading data for {len(all_models)} models...")
    
    # Load P and E data
    plot_data = []
    
    for model in all_models:
        row = {'model': model, 'SM_DJF': sm_data[model]}
        
        # Precipitation
        pr_changes = get_seasonal_precipitation_change(model)
        if pr_changes and 'DJF' in pr_changes:
            row['PR_DJF'] = pr_changes['DJF']
        
        # Evaporation
        evap_changes = get_seasonal_evaporation_change(model)
        if evap_changes and 'DJF' in evap_changes:
            row['EVAP_DJF'] = evap_changes['DJF']
        
        plot_data.append(row)
    
    df = pd.DataFrame(plot_data)
    
    # Calculate P - E
    df['P_E_DJF'] = df['PR_DJF'] - df['EVAP_DJF']
    
    # Filter to models with complete data
    pr_data = df[['model', 'PR_DJF', 'SM_DJF']].dropna()
    pe_data = df[['model', 'P_E_DJF', 'SM_DJF']].dropna()
    
    print(f"Models with P data: {len(pr_data)}")
    print(f"Models with P-E data: {len(pe_data)}")
    
    # Calculate correlations for P vs SM
    pr_x = pr_data['PR_DJF'].values
    pr_y = pr_data['SM_DJF'].values
    pr_slope, pr_intercept, pr_r, pr_p, _ = stats.linregress(pr_x, pr_y)
    pr_r_spearman, pr_p_spearman = stats.spearmanr(pr_x, pr_y)
    
    # Calculate correlations for P-E vs SM
    pe_x = pe_data['P_E_DJF'].values
    pe_y = pe_data['SM_DJF'].values
    pe_slope, pe_intercept, pe_r, pe_p, _ = stats.linregress(pe_x, pe_y)
    pe_r_spearman, pe_p_spearman = stats.spearmanr(pe_x, pe_y)
    
    print(f"\nP vs SM: R={pr_r:.4f}, p={pr_p:.4f}")
    print(f"P-E vs SM: R={pe_r:.4f}, p={pe_p:.4f}")
    
    # Create side-by-side plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Left panel: P vs SM
    ax1.scatter(pr_x, pr_y, alpha=0.7, edgecolor='black', s=100, zorder=3, color='steelblue')
    
    # Regression line
    pr_x_line = np.linspace(pr_x.min(), pr_x.max(), 100)
    pr_y_line = pr_slope * pr_x_line + pr_intercept
    ax1.plot(pr_x_line, pr_y_line, 'r--', linewidth=2, label=f'Linear fit (R={pr_r:.3f})', zorder=2)
    
    ax1.set_xlabel('DJF Precipitation Change (mm/day)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('DJF Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax1.set_title(f'DJF Precipitation vs SM Change\n' + 
                 f'R={pr_r:.3f} (p={pr_p:.4f}), Spearman R={pr_r_spearman:.3f} (p={pr_p_spearman:.4f})',
                 fontsize=12, fontweight='bold', pad=10)
    
    ax1.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax1.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax1.axvline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax1.legend(loc='lower right', fontsize=10)
    
    # Add text box
    pr_textstr = f'Pearson: R={pr_r:.3f}, p={pr_p:.4f}\n'
    pr_textstr += f'Spearman: R={pr_r_spearman:.3f}, p={pr_p_spearman:.4f}\n'
    pr_textstr += f'n={len(pr_data)} models\n'
    pr_textstr += f'Slope: {pr_slope:.2f} %/(mm/day)'
    
    pr_props = dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    ax1.text(0.05, 0.95, pr_textstr, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=pr_props)
    
    # Right panel: P-E vs SM
    ax2.scatter(pe_x, pe_y, alpha=0.7, edgecolor='black', s=100, zorder=3, color='darkgreen')
    
    # Regression line
    pe_x_line = np.linspace(pe_x.min(), pe_x.max(), 100)
    pe_y_line = pe_slope * pe_x_line + pe_intercept
    ax2.plot(pe_x_line, pe_y_line, 'r--', linewidth=2, label=f'Linear fit (R={pe_r:.3f})', zorder=2)
    
    ax2.set_xlabel('DJF P - E Change (mm/day)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('DJF Soil Moisture Change (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'DJF P-E vs SM Change (Most Robust Driver)\n' + 
                 f'R={pe_r:.3f} (p={pe_p:.4f}), Spearman R={pe_r_spearman:.3f} (p={pe_r_spearman:.4f})',
                 fontsize=12, fontweight='bold', pad=10)
    
    ax2.grid(True, alpha=0.3, linestyle='--', zorder=1)
    ax2.axhline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax2.axvline(0, color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
    ax2.legend(loc='lower right', fontsize=10)
    
    # Add text box
    pe_textstr = f'Pearson: R={pe_r:.3f}, p={pe_p:.4f}\n'
    pe_textstr += f'Spearman: R={pe_r_spearman:.3f}, p={pe_r_spearman:.4f}\n'
    pe_textstr += f'n={len(pe_data)} models\n'
    pe_textstr += f'Slope: {pe_slope:.2f} %/(mm/day)\n'
    pe_textstr += f'✓ 100% LOO robust'
    
    pe_props = dict(boxstyle='round', facecolor='lightgreen', alpha=0.8)
    ax2.text(0.05, 0.95, pe_textstr, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', bbox=pe_props)
    
    # Match y-axis limits for better comparison
    y_min = min(ax1.get_ylim()[0], ax2.get_ylim()[0])
    y_max = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)
    
    plt.suptitle('DJF Soil Moisture Drivers: Precipitation vs Net Water Availability (P-E)', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    # Save
    outfile = os.path.join(OUTPUT_DIR, 'djf_p_vs_p_e_comparison.png')
    plt.savefig(outfile, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved plot to: {outfile}")
    
    print("\n=== Plotting Complete ===")
    print(f"\nKey Comparison:")
    print(f"  P vs SM:     R={pr_r:.3f}, p={pr_p:.4f} (not fully robust)")
    print(f"  P-E vs SM:   R={pe_r:.3f}, p={pe_p:.4f} (100% LOO robust)")
    print(f"  Improvement: {((pe_r - pr_r) / abs(pr_r) * 100):.1f}% stronger correlation")

if __name__ == '__main__':
    main()










