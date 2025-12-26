#!/usr/bin/env python3
"""
Test figure: Historical Mean Snow vs Future Percentage Soil Moisture Change
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy import stats
import seaborn as sns

# Import our custom utility functions
from compute_metrics_utils import compute_all_regional_metrics

# Configuration
DATA_DIR = '../data'
OUTPUT_DIR = '../output'
SNOW_TS_D01_FILE = '../../timeseries_data/snow/regional_timeseries_snow_d01_historical.nc'
SNOW_TS_D02_FILE = '../../timeseries_data/snow/regional_timeseries_snow_d02_historical.nc'

def compute_historical_mean_snow():
    """Compute historical mean snow from time series files"""
    print("  Computing historical mean snow from time series files...")
    
    snow_metrics = []
    
    # Process both domains
    for domain, file_path in [('d01', SNOW_TS_D01_FILE), ('d02', SNOW_TS_D02_FILE)]:
        print(f"    Processing {domain} domain...")
        
        if not os.path.exists(file_path):
            print(f"      Warning: Snow time series file not found: {file_path}")
            continue
        
        try:
            with xr.open_dataset(file_path) as ds:
                if 'regional_mean_swe' not in ds:
                    print(f"      Warning: 'regional_mean_swe' variable not found in {file_path}")
                    continue
                
                swe_data = ds['regional_mean_swe']
                
                # Process each model
                for model_name in swe_data.model.values:
                    try:
                        model_swe = swe_data.sel(model=model_name)
                        
                        # Calculate historical mean (time average)
                        hist_mean_swe = model_swe.mean(dim='time', skipna=True).item()
                        
                        if not np.isnan(hist_mean_swe):
                            snow_metrics.append({
                                'domain': domain,
                                'model': model_name,
                                'hist_mean_swe': hist_mean_swe
                            })
                            print(f"        {model_name}: {hist_mean_swe:.2f} kg/m²")
                        else:
                            print(f"        {model_name}: NaN (skipping)")
                            
                    except Exception as e:
                        print(f"        Error processing {model_name}: {e}")
                        
        except Exception as e:
            print(f"      Error opening {file_path}: {e}")
    
    return pd.DataFrame(snow_metrics)

def main():
    print("Creating test figure: Historical Mean Snow vs Soil Moisture Change...")
    
    # Get soil moisture metrics (contains percentage change data)
    print("  Computing soil moisture metrics...")
    sm_df = compute_all_regional_metrics(DATA_DIR)
    
    if sm_df.empty:
        print("Error: No soil moisture metrics computed.")
        return
    
    # Compute historical mean snow metrics
    snow_df = compute_historical_mean_snow()
    
    if snow_df.empty:
        print("Error: No snow metrics computed.")
        return
    
    # Prepare data for merging
    # For soil moisture: keep only models with valid percentage change
    sm_valid = sm_df.dropna(subset=['pct_change']).copy()
    
    # Convert ensemble names to domain format for merging
    sm_valid['domain'] = sm_valid['ensemble'].replace({
        'wus_d01': 'd01', 
        'wus_d02': 'd02',
        'era5_d01': 'd01',
        'era5_d02': 'd02'
    })
    
    # Filter to only WUS-D3 ensembles (since snow data is from WUS-D3 models)
    sm_valid = sm_valid[sm_valid['ensemble'].isin(['wus_d01', 'wus_d02'])].copy()
    
    # Find models that exist in both d01 and d02 domains
    d01_models = set(snow_df[snow_df['domain'] == 'd01']['model'].tolist())
    d02_models = set(snow_df[snow_df['domain'] == 'd02']['model'].tolist())
    overlapping_models = d01_models & d02_models
    
    print(f"  Snow models in d01: {len(d01_models)}")
    print(f"  Snow models in d02: {len(d02_models)}")
    print(f"  Overlapping models: {len(overlapping_models)}")
    print(f"  Filtering to only include overlapping models: {sorted(overlapping_models)}")
    
    # Filter both datasets to only include overlapping models
    snow_df_filtered = snow_df[snow_df['model'].isin(overlapping_models)].copy()
    sm_valid_filtered = sm_valid[sm_valid['model'].isin(overlapping_models)].copy()
    
    print(f"  Found {len(sm_valid_filtered)} soil moisture entries with valid percentage change (filtered)")
    print(f"  Found {len(snow_df_filtered)} historical mean snow entries (filtered)")
    
    # Merge datasets
    merged_df = pd.merge(
        sm_valid_filtered[['ensemble', 'model', 'domain', 'pct_change']], 
        snow_df_filtered[['domain', 'model', 'hist_mean_swe']], 
        on=['domain', 'model'], 
        how='inner'
    )
    
    print(f"  Merged dataset has {len(merged_df)} entries")
    
    if merged_df.empty:
        print("Error: No data after merging snow and soil moisture metrics")
        print("Debug info:")
        print("SM models:", sorted(sm_valid_filtered['model'].unique()))
        print("Snow models:", sorted(snow_df_filtered['model'].unique()))
        return
    
    # Create the plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Get unique ensembles and assign colors
    ensembles = sorted(merged_df['ensemble'].unique())
    palette = sns.color_palette("husl", n_colors=len(ensembles))
    ensemble_colors = {ensemble: palette[i] for i, ensemble in enumerate(ensembles)}
    
    # Ensemble display names
    ensemble_display_names = {
        'wus_d01': 'WUS-D3 (45km)',
        'wus_d02': 'WUS-D3 (9km)'
    }
    
    # Calculate and print average values for each ensemble
    print("\nAverage values for each ensemble:")
    
    # Plot data points for each ensemble
    for ensemble_name in ensembles:
        ensemble_subset = merged_df[merged_df['ensemble'] == ensemble_name]
        if ensemble_subset.empty:
            continue
        
        # Calculate averages
        avg_mean_snow = ensemble_subset['hist_mean_swe'].mean()
        avg_sm_change = ensemble_subset['pct_change'].mean()
        
        display_name = ensemble_display_names.get(ensemble_name, ensemble_name)
        
        print(f"  {display_name}: {len(ensemble_subset)} models")
        print(f"    Average Historical Mean Snow: {avg_mean_snow:.2f} kg/m²")
        print(f"    Average SM Change: {avg_sm_change:.2f}%")
            
        # Scatter plot
        ax.scatter(ensemble_subset['hist_mean_swe'], ensemble_subset['pct_change'], 
                  color=ensemble_colors[ensemble_name], s=70, alpha=0.75, label=display_name)
    
    # Calculate and plot single combined trend line across all data
    all_x_vals = merged_df['hist_mean_swe'].values
    all_y_vals = merged_df['pct_change'].values
    
    valid_mask = ~(np.isnan(all_x_vals) | np.isnan(all_y_vals))
    x_clean = all_x_vals[valid_mask]
    y_clean = all_y_vals[valid_mask]
    
    if len(x_clean) >= 2:
        slope, intercept, r_val, p_val, _ = stats.linregress(x_clean, y_clean)
        x_trend = np.array([x_clean.min(), x_clean.max()])
        y_trend = intercept + slope * x_trend
        ax.plot(x_trend, y_trend, linestyle='--', color='black', 
               linewidth=2, label=f'Combined Trend (R={r_val:.2f}, p={p_val:.3f})')
        
        print(f"\nCombined trend line statistics:")
        print(f"  Correlation coefficient (R): {r_val:.3f}")
        print(f"  P-value: {p_val:.3f}")
        print(f"  Slope: {slope:.3f} %/(kg/m²)")
        print(f"  Sample size: {len(x_clean)} models")
    
    # Formatting
    ax.set_xlabel('Historical Mean Snow (kg/m²)', fontsize=12)
    ax.set_ylabel('Percentage Change in Mean Soil Moisture (%)', fontsize=12)
    ax.set_title('Historical Mean Snow vs Future Soil Moisture Change (Overlapping Models)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)
    
    # Clean up spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Save figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, 'test_snow_vs_sm_change.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    
    # Print summary statistics
    print("\nSummary statistics (overlapping models only):")
    for ensemble in ensembles:
        subset = merged_df[merged_df['ensemble'] == ensemble]
        if len(subset) > 0:
            display_name = ensemble_display_names.get(ensemble, ensemble)
            print(f"  {display_name}: {len(subset)} models")
            print(f"    Historical mean snow range: {subset['hist_mean_swe'].min():.1f} - {subset['hist_mean_swe'].max():.1f} kg/m²")
            print(f"    SM change range: {subset['pct_change'].min():.1f} - {subset['pct_change'].max():.1f} %")
    
    plt.close()

if __name__ == '__main__':
    main() 