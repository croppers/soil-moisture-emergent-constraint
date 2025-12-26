#!/usr/bin/env python3
"""
List all GCM models and their variants
"""

import pandas as pd
from compute_metrics_utils import compute_all_regional_metrics

def main():
    print("=== All GCM Models and Variants ===\n")
    
    # Get soil moisture metrics
    df = compute_all_regional_metrics('../data')
    
    # Also load snow metrics to see if there are additional models
    try:
        snow_df = pd.read_csv('../data/timeseries_data/regional_metrics_snow.csv')
        print("Snow metrics available for comparison.\n")
    except:
        snow_df = pd.DataFrame()
        print("Snow metrics not available.\n")
    
    # List models by ensemble
    for ensemble in sorted(df['ensemble'].unique()):
        subset = df[df['ensemble'] == ensemble]
        models = sorted(subset['model'].unique())
        
        print(f"{ensemble.upper()}: {len(models)} models")
        for model in models:
            print(f"  - {model}")
        print()
    
    # Get unique model names across all ensembles (excluding ERA5)
    gcm_models = set()
    for ensemble in df['ensemble'].unique():
        if 'era5' not in ensemble:
            subset = df[df['ensemble'] == ensemble]
            gcm_models.update(subset['model'].unique())
    
    print(f"=== Unique GCM Models (excluding ERA5): {len(gcm_models)} ===")
    for model in sorted(gcm_models):
        print(f"  - {model}")
    
    print(f"\n=== Model Availability by Domain ===")
    
    # Check WUS-D3 model availability
    wus_d01_models = set(df[df['ensemble'] == 'wus_d01']['model'].unique()) if 'wus_d01' in df['ensemble'].values else set()
    wus_d02_models = set(df[df['ensemble'] == 'wus_d02']['model'].unique()) if 'wus_d02' in df['ensemble'].values else set()
    cmip6_models = set(df[df['ensemble'] == 'cmip6']['model'].unique()) if 'cmip6' in df['ensemble'].values else set()
    
    print(f"WUS-D3 d01 (45km): {len(wus_d01_models)} models")
    print(f"WUS-D3 d02 (9km): {len(wus_d02_models)} models") 
    print(f"CMIP6: {len(cmip6_models)} models")
    
    # Check overlap
    if wus_d01_models and wus_d02_models:
        overlap = wus_d01_models.intersection(wus_d02_models)
        print(f"Models in both WUS-D3 domains: {len(overlap)}")
        if len(overlap) != len(wus_d01_models) or len(overlap) != len(wus_d02_models):
            d01_only = wus_d01_models - wus_d02_models
            d02_only = wus_d02_models - wus_d01_models
            if d01_only:
                print(f"  d01 only: {sorted(d01_only)}")
            if d02_only:
                print(f"  d02 only: {sorted(d02_only)}")

if __name__ == '__main__':
    main() 