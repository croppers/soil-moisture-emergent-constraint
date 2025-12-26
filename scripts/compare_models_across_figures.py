#!/usr/bin/env python3
"""
Compare which models are used in each figure to check for consistency.
"""

import sys
import pandas as pd

# Import existing functions
sys.path.insert(0, 'scripts')
from investigate_annual_vs_seasonal_correlation_evap import get_seasonal_evaporation_change
from investigate_annual_vs_seasonal_correlation import get_seasonal_precipitation_change
from investigate_annual_vs_seasonal_correlation_tas import get_seasonal_temperature_change
from investigate_annual_vs_seasonal_correlation_runoff import get_seasonal_runoff_change

def get_seasonal_sm_change_data():
    """Get seasonal and annual soil moisture change data (CMIP6 only)."""
    import xarray as xr
    
    SEASONS = {
        'DJF': [12, 1, 2],
        'MAM': [3, 4, 5],
        'JJA': [6, 7, 8],
        'SON': [9, 10, 11]
    }
    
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

def get_all_models():
    """Get list of all available models from SM data."""
    import xarray as xr
    models = set()
    try:
        hist_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc'
        fut_file = 'data/timeseries_data/cmip6/regional_timeseries_1x1deg_future.nc'
        
        with xr.open_dataset(hist_file, decode_times=True, engine='h5netcdf') as ds_hist:
            with xr.open_dataset(fut_file, decode_times=True, engine='h5netcdf') as ds_fut:
                if 'model' in ds_hist.dims and 'model' in ds_fut.dims:
                    hist_models = {str(m).upper(): m for m in ds_hist.model.values}
                    fut_models = {str(m).upper(): m for m in ds_fut.model.values}
                    models = set(hist_models.keys()) & set(fut_models.keys())
    except Exception as e:
        print(f"Error loading model list: {e}")
    return sorted(list(models))

def main():
    print("=== Comparing Models Used Across Figures ===\n")
    
    # Get all models from SM data
    all_models = get_all_models()
    print(f"Total models in SM dataset: {len(all_models)}\n")
    
    # Figure 1: evap_vs_precip_temp_correlation.png
    # Uses models that have evap, precip, AND temp data
    print("Figure 1: evap_vs_precip_temp_correlation.png")
    print("  (Evap vs Precip/Temp - requires all three variables)")
    models_fig1 = set()
    for model in all_models:
        evap = get_seasonal_evaporation_change(model)
        pr = get_seasonal_precipitation_change(model)
        tas = get_seasonal_temperature_change(model)
        if evap and 'Annual' in evap and pr and 'Annual' in pr and tas and 'Annual' in tas:
            models_fig1.add(model)
    models_fig1 = sorted(list(models_fig1))
    print(f"  Models used: {len(models_fig1)}")
    print(f"  {models_fig1}\n")
    
    # Figure 2: annual_evap_precip_sm_comparison.png
    # Uses models that have SM, evap, AND precip data
    print("Figure 2: annual_evap_precip_sm_comparison.png")
    print("  (Evap/Precip/P-E vs SM - requires SM, evap, and precip)")
    sm_data = get_seasonal_sm_change_data()
    models_fig2 = set()
    for model in all_models:
        if model in sm_data and 'Annual' in sm_data[model]:
            evap = get_seasonal_evaporation_change(model)
            pr = get_seasonal_precipitation_change(model)
            if evap and 'Annual' in evap and pr and 'Annual' in pr:
                models_fig2.add(model)
    models_fig2 = sorted(list(models_fig2))
    print(f"  Models used: {len(models_fig2)}")
    print(f"  {models_fig2}\n")
    
    # Figure 3: annual_p_vs_p_e_r_comparison.png
    # Uses models that have SM, precip, evap, AND runoff data
    print("Figure 3: annual_p_vs_p_e_r_comparison.png")
    print("  (P vs P-E-R vs SM - requires SM, precip, evap, and runoff)")
    models_fig3 = set()
    for model in all_models:
        if model in sm_data and 'Annual' in sm_data[model]:
            pr = get_seasonal_precipitation_change(model)
            evap = get_seasonal_evaporation_change(model)
            mrro = get_seasonal_runoff_change(model)
            if pr and 'Annual' in pr and evap and 'Annual' in evap and mrro and 'Annual' in mrro:
                models_fig3.add(model)
    models_fig3 = sorted(list(models_fig3))
    print(f"  Models used: {len(models_fig3)}")
    print(f"  {models_fig3}\n")
    
    # Compare model sets
    print("=== Model Comparison ===\n")
    
    # Models in all three figures
    common_all = set(models_fig1) & set(models_fig2) & set(models_fig3)
    print(f"Models in ALL three figures: {len(common_all)}")
    if common_all:
        print(f"  {sorted(list(common_all))}\n")
    else:
        print("  None\n")
    
    # Models only in figure 1
    only_fig1 = set(models_fig1) - set(models_fig2) - set(models_fig3)
    if only_fig1:
        print(f"Models ONLY in Figure 1: {len(only_fig1)}")
        print(f"  {sorted(list(only_fig1))}\n")
    
    # Models only in figure 2
    only_fig2 = set(models_fig2) - set(models_fig1) - set(models_fig3)
    if only_fig2:
        print(f"Models ONLY in Figure 2: {len(only_fig2)}")
        print(f"  {sorted(list(only_fig2))}\n")
    
    # Models only in figure 3
    only_fig3 = set(models_fig3) - set(models_fig1) - set(models_fig2)
    if only_fig3:
        print(f"Models ONLY in Figure 3: {len(only_fig3)}")
        print(f"  {sorted(list(only_fig3))}\n")
    
    # Models in fig1 but not fig2
    fig1_not_fig2 = set(models_fig1) - set(models_fig2)
    if fig1_not_fig2:
        print(f"Models in Figure 1 but NOT in Figure 2: {len(fig1_not_fig2)}")
        print(f"  {sorted(list(fig1_not_fig2))}\n")
    
    # Models in fig2 but not fig1
    fig2_not_fig1 = set(models_fig2) - set(models_fig1)
    if fig2_not_fig1:
        print(f"Models in Figure 2 but NOT in Figure 1: {len(fig2_not_fig1)}")
        print(f"  {sorted(list(fig2_not_fig1))}\n")
    
    # Summary
    print("=== Summary ===\n")
    print(f"Figure 1 (Evap vs Precip/Temp): {len(models_fig1)} models")
    print(f"Figure 2 (Evap/Precip/P-E vs SM): {len(models_fig2)} models")
    print(f"Figure 3 (P vs P-E-R vs SM): {len(models_fig3)} models (estimated)")
    print(f"\nCommon to all: {len(common_all)} models")
    
    if len(models_fig1) != len(models_fig2) or len(models_fig2) != len(models_fig3):
        print("\n⚠️  WARNING: Figures are using DIFFERENT numbers of models!")
        print("   This could affect comparability of correlation results.")
    else:
        print("\n✓ All figures use the same number of models.")

if __name__ == '__main__':
    main()

