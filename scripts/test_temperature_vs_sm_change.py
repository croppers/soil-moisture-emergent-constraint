#!/usr/bin/env python3
"""
Test figure: Temperature Change (Future - Historical) vs Future Percentage Soil Moisture Change
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xarray as xr
from scipy import stats
import seaborn as sns
import glob

# Import our custom utility functions
from compute_metrics_utils import compute_all_regional_metrics

# Configuration
DATA_DIR = '../data'
OUTPUT_DIR = '../output'
T2_CHANGE_FILE = '../../timeseries_data/regional_t2_absolute_change.csv'

# Regional bounds (same as soil moisture analysis)
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS = (245, 260)  # 0-360 convention

def load_temperature_change():
    """Load temperature change (future - historical) from CSV file"""
    print("  Loading temperature change (future - historical) from CSV file...")
    
    if not os.path.exists(T2_CHANGE_FILE):
        print(f"Error: Temperature change file not found: {T2_CHANGE_FILE}")
        return pd.DataFrame()
    
    try:
        temp_df = pd.read_csv(T2_CHANGE_FILE)
        print(f"  Loaded {len(temp_df)} temperature change entries")
        
        # Print summary of loaded data
        for domain in temp_df['domain'].unique():
            domain_subset = temp_df[temp_df['domain'] == domain]
            print(f"    {domain}: {len(domain_subset)} models")
            print(f"      Temperature change range: {domain_subset['regional_t2_abs_change_celsius'].min():.1f} - {domain_subset['regional_t2_abs_change_celsius'].max():.1f} °C")
        
        return temp_df
        
    except Exception as e:
        print(f"Error loading temperature change file: {e}")
        return pd.DataFrame()

def main():
    print("Creating test figure: Temperature Change vs Soil Moisture Change...")
    
    # Get soil moisture metrics (contains percentage change data)
    print("  Computing soil moisture metrics...")
    sm_df = compute_all_regional_metrics(DATA_DIR)
    
    if sm_df.empty:
        print("Error: No soil moisture metrics computed.")
        return
    
    # Load temperature change metrics
    temp_df = load_temperature_change()
    
    if temp_df.empty:
        print("Error: No temperature change metrics loaded.")
        return
    
    # Find models that exist in both d01 and d02 domains
    d01_models = set(temp_df[temp_df['domain'] == 'd01']['model'].tolist())
    d02_models = set(temp_df[temp_df['domain'] == 'd02']['model'].tolist())
    overlapping_models = d01_models & d02_models
    
    print(f"  Models in d01: {len(d01_models)}")
    print(f"  Models in d02: {len(d02_models)}")
    print(f"  Overlapping models: {len(overlapping_models)}")
    print(f"  Filtering to only include overlapping models: {sorted(overlapping_models)}")
    
    # Filter temperature data to only include overlapping models
    temp_df_filtered = temp_df[temp_df['model'].isin(overlapping_models)].copy()
    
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
    
    # Filter to only WUS-D3 ensembles (since temperature data is from WUS-D3 models)
    sm_valid = sm_valid[sm_valid['ensemble'].isin(['wus_d01', 'wus_d02'])].copy()
    
    # Filter soil moisture data to only include overlapping models
    sm_valid_filtered = sm_valid[sm_valid['model'].isin(overlapping_models)].copy()
    
    print(f"  Found {len(sm_valid_filtered)} soil moisture entries with valid percentage change (filtered)")
    print(f"  Found {len(temp_df_filtered)} temperature change entries (filtered)")
    
    # Merge datasets
    merged_df = pd.merge(
        sm_valid_filtered[['ensemble', 'model', 'domain', 'pct_change']], 
        temp_df_filtered[['domain', 'model', 'regional_t2_abs_change_celsius']], 
        on=['domain', 'model'], 
        how='inner'
    )
    
    print(f"  Merged dataset has {len(merged_df)} entries")
    
    if merged_df.empty:
        print("Error: No data after merging temperature and soil moisture metrics")
        print("Debug info:")
        print("SM models:", sorted(sm_valid_filtered['model'].unique()))
        print("Temperature models:", sorted(temp_df_filtered['model'].unique()))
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
    ensemble_stats = {}
    
    # Plot data points and trend lines for each ensemble
    for ensemble_name in ensembles:
        ensemble_subset = merged_df[merged_df['ensemble'] == ensemble_name]
        if ensemble_subset.empty:
            continue
        
        # Calculate averages
        avg_temp_change = ensemble_subset['regional_t2_abs_change_celsius'].mean()
        avg_sm_change = ensemble_subset['pct_change'].mean()
        
        display_name = ensemble_display_names.get(ensemble_name, ensemble_name)
        ensemble_stats[ensemble_name] = {
            'display_name': display_name,
            'avg_temp_change': avg_temp_change,
            'avg_sm_change': avg_sm_change,
            'n_models': len(ensemble_subset)
        }
        
        print(f"  {display_name}: {len(ensemble_subset)} models")
        print(f"    Average Temperature Change: {avg_temp_change:.2f}°C")
        print(f"    Average SM Change: {avg_sm_change:.2f}%")
            
        # Scatter plot
        ax.scatter(ensemble_subset['regional_t2_abs_change_celsius'], ensemble_subset['pct_change'], 
                  color=ensemble_colors[ensemble_name], s=70, alpha=0.75, label='_nolegend_')
        
        # Calculate and plot trend line if enough points
        x_vals = ensemble_subset['regional_t2_abs_change_celsius'].values
        y_vals = ensemble_subset['pct_change'].values
        
        valid_mask = ~(np.isnan(x_vals) | np.isnan(y_vals))
        x_clean = x_vals[valid_mask]
        y_clean = y_vals[valid_mask]
        
        if len(x_clean) >= 2:
            slope, intercept, r_val, p_val, _ = stats.linregress(x_clean, y_clean)
            x_trend = np.array([x_clean.min(), x_clean.max()])
            y_trend = intercept + slope * x_trend
            ax.plot(x_trend, y_trend, linestyle='--', color=ensemble_colors[ensemble_name], 
                   linewidth=1.5, label=f'{display_name} (R={r_val:.2f}, p={p_val:.3f})')
        else:
            ax.plot([], [], color=ensemble_colors[ensemble_name], marker='o', linestyle='None', 
                   label=f'{display_name} (N<2)')
    
    # Formatting
    ax.set_xlabel('Temperature Change (Future - Historical) (°C)', fontsize=12)
    ax.set_ylabel('Percentage Change in Mean Soil Moisture (%)', fontsize=12)
    ax.set_title('Temperature Change vs Future Soil Moisture Change (Overlapping Models Only)', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)
    
    # Clean up spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Save figure
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, 'test_temperature_change_vs_sm_change_overlapping.png')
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
            print(f"    Temperature change range: {subset['regional_t2_abs_change_celsius'].min():.1f} - {subset['regional_t2_abs_change_celsius'].max():.1f} °C")
            print(f"    SM change range: {subset['pct_change'].min():.1f} - {subset['pct_change'].max():.1f} %")
    
    plt.close()

if __name__ == '__main__':
    main() 