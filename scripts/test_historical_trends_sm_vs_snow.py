#!/usr/bin/env python3
"""
Test figure: Historical Soil Moisture Trend vs Historical Snow Trend (per year)
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy import stats
import seaborn as sns

# Configuration
OUTPUT_DIR = '../output'
SNOW_TS_D01_FILE = '../../timeseries_data/snow/regional_timeseries_snow_d01_historical.nc'
SNOW_TS_D02_FILE = '../../timeseries_data/snow/regional_timeseries_snow_d02_historical.nc'
SM_TS_D01_FILE = '../../timeseries_data/wus_d3/regional_timeseries_d01_historical.nc'
SM_TS_D02_FILE = '../../timeseries_data/wus_d3/regional_timeseries_d02_historical.nc'

def compute_time_series_trend(time_series):
    """Compute linear trend (slope) of a time series in units per year"""
    # Convert time to years since start
    time_vals = time_series.time.values
    years = np.array([pd.Timestamp(t).year + (pd.Timestamp(t).dayofyear - 1) / 365.25 for t in time_vals])
    
    # Remove NaN values
    valid_mask = ~np.isnan(time_series.values)
    if valid_mask.sum() < 10:  # Need at least 10 valid points
        return np.nan
    
    years_clean = years[valid_mask]
    values_clean = time_series.values[valid_mask]
    
    # Compute linear regression (slope is the trend per year)
    slope, intercept, r_val, p_val, std_err = stats.linregress(years_clean, values_clean)
    
    return slope

def load_and_compute_trends():
    """Load time series data and compute trends for all models"""
    print("  Computing historical trends for soil moisture and snow...")
    
    trends_data = []
    
    # Process both domains
    for domain in ['d01', 'd02']:
        print(f"    Processing {domain} domain...")
        
        # File paths for this domain
        snow_file = SNOW_TS_D01_FILE if domain == 'd01' else SNOW_TS_D02_FILE
        sm_file = SM_TS_D01_FILE if domain == 'd01' else SM_TS_D02_FILE
        
        # Check if files exist
        if not os.path.exists(snow_file):
            print(f"      Warning: Snow time series file not found: {snow_file}")
            continue
        if not os.path.exists(sm_file):
            print(f"      Warning: SM time series file not found: {sm_file}")
            continue
        
        try:
            # Load snow data
            with xr.open_dataset(snow_file) as ds_snow:
                if 'regional_mean_swe' not in ds_snow:
                    print(f"      Warning: 'regional_mean_swe' not found in {snow_file}")
                    continue
                
                snow_data = ds_snow['regional_mean_swe']
                snow_models = list(snow_data.model.values)
            
            # Load soil moisture data  
            with xr.open_dataset(sm_file) as ds_sm:
                if 'regional_mean_sm' not in ds_sm:
                    print(f"      Warning: 'regional_mean_sm' not found in {sm_file}")
                    continue
                
                sm_data = ds_sm['regional_mean_sm']
                sm_models = list(sm_data.model.values)
            
            # Find overlapping models
            overlapping_models = list(set(snow_models) & set(sm_models))
            print(f"      Found {len(overlapping_models)} overlapping models")
            
            # Compute trends for each overlapping model
            for model_name in overlapping_models:
                try:
                    # Get time series for this model
                    snow_ts = snow_data.sel(model=model_name)
                    sm_ts = sm_data.sel(model=model_name)
                    
                    # Compute trends (slope per year)
                    snow_trend = compute_time_series_trend(snow_ts)
                    sm_trend = compute_time_series_trend(sm_ts)
                    
                    if not (np.isnan(snow_trend) or np.isnan(sm_trend)):
                        trends_data.append({
                            'domain': domain,
                            'model': model_name,
                            'snow_trend_per_year': snow_trend,
                            'sm_trend_per_year': sm_trend
                        })
                        print(f"        {model_name}: Snow trend = {snow_trend:.3f} kg/m²/yr, SM trend = {sm_trend:.3f} kg/m²/yr")
                    else:
                        print(f"        {model_name}: Invalid trends (skipping)")
                        
                except Exception as e:
                    print(f"        Error processing {model_name}: {e}")
                    
        except Exception as e:
            print(f"      Error loading data for {domain}: {e}")
    
    return pd.DataFrame(trends_data)

def main():
    print("Creating test figure: Historical SM Trend vs Historical Snow Trend...")
    
    # Load data and compute trends
    trends_df = load_and_compute_trends()
    
    if trends_df.empty:
        print("Error: No trend data computed.")
        return
    
    # Find models that exist in both d01 and d02 domains
    d01_models = set(trends_df[trends_df['domain'] == 'd01']['model'].tolist())
    d02_models = set(trends_df[trends_df['domain'] == 'd02']['model'].tolist())
    overlapping_models = d01_models & d02_models
    
    print(f"  Models in d01: {len(d01_models)}")
    print(f"  Models in d02: {len(d02_models)}")
    print(f"  Overlapping models: {len(overlapping_models)}")
    print(f"  Filtering to only include overlapping models: {sorted(overlapping_models)}")
    
    # Filter to only include overlapping models
    trends_df_filtered = trends_df[trends_df['model'].isin(overlapping_models)].copy()
    
    print(f"  Found {len(trends_df_filtered)} entries (filtered)")
    
    if trends_df_filtered.empty:
        print("Error: No data after filtering to overlapping models")
        return
    
    # Create the plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Get unique domains and assign colors
    domains = sorted(trends_df_filtered['domain'].unique())
    palette = sns.color_palette("husl", n_colors=len(domains))
    domain_colors = {domain: palette[i] for i, domain in enumerate(domains)}
    
    # Domain display names
    domain_display_names = {
        'd01': 'WUS-D3 (45km)',
        'd02': 'WUS-D3 (9km)'
    }
    
    # Calculate and print average values for each domain
    print("\nAverage trends for each domain:")
    
    # Plot data points for each domain
    for domain_name in domains:
        domain_subset = trends_df_filtered[trends_df_filtered['domain'] == domain_name]
        if domain_subset.empty:
            continue
        
        # Calculate averages
        avg_snow_trend = domain_subset['snow_trend_per_year'].mean()
        avg_sm_trend = domain_subset['sm_trend_per_year'].mean()
        
        display_name = domain_display_names.get(domain_name, domain_name)
        
        print(f"  {display_name}: {len(domain_subset)} models")
        print(f"    Average Snow Trend: {avg_snow_trend:.3f} kg/m²/yr")
        print(f"    Average SM Trend: {avg_sm_trend:.3f} kg/m²/yr")
            
        # Scatter plot
        ax.scatter(domain_subset['snow_trend_per_year'], domain_subset['sm_trend_per_year'], 
                  color=domain_colors[domain_name], s=70, alpha=0.75, label=display_name)
    
    # Calculate and plot single combined trend line across all data
    all_x_vals = trends_df_filtered['snow_trend_per_year'].values
    all_y_vals = trends_df_filtered['sm_trend_per_year'].values
    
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
        print(f"  Slope: {slope:.3f}")
        print(f"  Sample size: {len(x_clean)} models")
    
    # Add reference lines at zero
    ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    ax.axvline(x=0, color='gray', linestyle=':', alpha=0.5)
    
    # Formatting
    ax.set_xlabel('Historical Snow Trend (kg/m²/yr)', fontsize=12)
    ax.set_ylabel('Historical Soil Moisture Trend (kg/m²/yr)', fontsize=12)
    ax.set_title('Historical Snow Trend vs Historical Soil Moisture Trend (1980-2014)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)
    
    # Clean up spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Save figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, 'test_historical_trends_sm_vs_snow.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved: {output_path}")
    
    # Print summary statistics
    print("\nSummary statistics (overlapping models only):")
    for domain in domains:
        subset = trends_df_filtered[trends_df_filtered['domain'] == domain]
        if len(subset) > 0:
            display_name = domain_display_names.get(domain, domain)
            print(f"  {display_name}: {len(subset)} models")
            print(f"    Snow trend range: {subset['snow_trend_per_year'].min():.3f} - {subset['snow_trend_per_year'].max():.3f} kg/m²/yr")
            print(f"    SM trend range: {subset['sm_trend_per_year'].min():.3f} - {subset['sm_trend_per_year'].max():.3f} kg/m²/yr")
    
    plt.close()

if __name__ == '__main__':
    main() 