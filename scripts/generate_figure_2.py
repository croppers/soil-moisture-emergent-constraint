#!/usr/bin/env python3
"""
Simplified script to generate Figure 2: Soil Moisture Regional Climatologies
Based on the original plot_regional_climatologies.py
"""

import os
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import glob
from matplotlib.legend_handler import HandlerTuple

# Configuration
DATA_DIR = 'data'
OUTPUT_DIR = 'output/figures'

# Font sizes aligned with Figure 1 styling
TITLE_FONTSIZE = 16
SUBPLOT_TITLE_FONTSIZE = 16 
LABEL_FONTSIZE = 14
TICK_LABEL_FONTSIZE = 13
LEGEND_FONTSIZE = 13
PANEL_LETTER_FONTSIZE = 16

# Colors to match original
PLOT_COLORS = {
    'wus_d3_45km': (0/255, 158/255, 115/255),     # Bluish green
    'wus_d3_9km': (86/255, 180/255, 233/255),    # Sky blue
    'cmip6_swe': (204/255, 121/255, 167/255),    # Reddish purple
    'snodas': (0, 0, 0)                         # Black
}

MONTH_NAMES = [pd.Timestamp(f'2000-{m}-01').strftime('%b') for m in range(1, 13)]

REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100) 

# Time period for historical climatology (matches other figures)
HIST_YEARS = (1980, 2014)

# Soil moisture Ensemble Definitions
SOIL_ENSEMBLE_DEFINITIONS = {
    'WUS-D01_SM': {'path': f'{DATA_DIR}/timeseries_data/wus_d3/regional_timeseries_d01_historical.nc', 'label': 'WUS-D3', 'var': 'regional_mean_sm', 'processing_type': 'timeseries', 'color_key': 'wus_d3_45km'},
    'CMIP6_SM_ENSEMBLE': {'path': f'{DATA_DIR}/timeseries_data/cmip6/regional_timeseries_1x1deg_historical.nc', 'label': 'CMIP6', 'var': 'regional_mean_sm', 'processing_type': 'timeseries', 'color_key': 'cmip6_swe'}
}
SOIL_ENSEMBLE_ORDER = ['WUS-D01_SM', 'CMIP6_SM_ENSEMBLE']
SOIL_BOXPLOT_ORDER_KEYS = ['CMIP6_SM_ENSEMBLE', 'WUS-D01_SM']

# Custom legend handler for displaying a line with shading
class HandlerLineWithShading(HandlerTuple):
    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        rect, line = orig_handle
        rect_patch = plt.Rectangle((xdescent, ydescent), width, height, 
                                 facecolor=rect.get_facecolor(),
                                 alpha=rect.get_alpha(),
                                 transform=trans)
        line_y = ydescent + height / 2
        line_patch = plt.Line2D([xdescent, xdescent + width], [line_y, line_y],
                              color=line.get_color(),
                              linestyle=line.get_linestyle(),
                              linewidth=line.get_linewidth(),
                              transform=trans)
        return [rect_patch, line_patch]

def compute_metrics(pred, ref):
    """Compute R², RMSE, and Pearson correlation coefficient"""
    ss_res = np.sum((ref - pred) ** 2)
    ss_tot = np.sum((ref - np.mean(ref)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    rmse = np.sqrt(np.mean((pred - ref) ** 2))
    
    # Calculate Pearson correlation coefficient (better for climatological patterns)
    pearson_corr = np.corrcoef(pred, ref)[0, 1] if len(pred) > 1 else np.nan
    
    return r2, rmse, pearson_corr

def get_layer_thickness_m(da):
    """Attempt to infer the soil layer thickness in meters from data attributes."""
    attrs = da.attrs if hasattr(da, 'attrs') else {}
    if 'layer_depth_cm' in attrs:
        val = attrs['layer_depth_cm']
        try:
            if isinstance(val, str) and '-' in val:
                parts = [float(p) for p in val.split('-') if p.strip().replace('.', '').isdigit()]
                if len(parts) == 2:
                    return abs(parts[1] - parts[0]) / 100.0
            return float(val) / 100.0
        except Exception:
            pass
    if 'surface_depth_m' in attrs:
        try:
            return float(attrs['surface_depth_m'])
        except Exception:
            pass
    return 0.1  # Default to 0.1 m for 0–10 cm surface layer

def convert_to_mass_flux(da):
    """Convert volumetric soil moisture (m^3/m^3) to kg m⁻² given layer thickness."""
    if 'units' in da.attrs and ('m^3/m^3' in da.attrs['units'] or 'm³/m³' in da.attrs['units']):
        depth_m = get_layer_thickness_m(da)
        return da * depth_m * 1000.0  # ρ_w ≈ 1000 kg m⁻³
    return da  # Assume already kg m⁻² if units not volumetric

def get_regional_mean_series(data_array, lat_bounds, lon_bounds_180):
    """Process spatial data to regional mean time series"""
    processed_da = data_array.copy()
    lat_coord_names = ['lat', 'latitude', 'nav_lat', 'LATITUDE', 'LAT']
    lon_coord_names = ['lon', 'longitude', 'nav_lon', 'LONGITUDE', 'LON']
    actual_lat_coord, actual_lon_coord = None, None
    for lc_name in lat_coord_names: 
        if lc_name in processed_da.coords or lc_name in processed_da.dims: actual_lat_coord = lc_name; break
    for lc_name in lon_coord_names: 
        if lc_name in processed_da.coords or lc_name in processed_da.dims: actual_lon_coord = lc_name; break
    
    if not actual_lat_coord or not actual_lon_coord: 
        print(f"Warning: Could not find standard lat/lon coordinate names for regional mean calculation. Data might be pre-averaged.")
        # If data is 1D (time only), assume it's already a regional mean
        if 'time' in processed_da.dims and processed_da.ndim == 1:
            return processed_da
        return None

    if np.any(processed_da[actual_lon_coord] > 180):
        processed_da = processed_da.assign_coords(
            {actual_lon_coord: (((processed_da[actual_lon_coord] + 180) % 360) - 180)}
        )
    
    # Ensure lat/lon are dimensions for selection if they are coordinates
    if actual_lat_coord not in processed_da.dims and actual_lat_coord in processed_da.coords:
        processed_da = processed_da.set_index({actual_lat_coord: actual_lat_coord})
    if actual_lon_coord not in processed_da.dims and actual_lon_coord in processed_da.coords:
        processed_da = processed_da.set_index({actual_lon_coord: actual_lon_coord})

    mask = (
        (processed_da[actual_lat_coord] >= lat_bounds[0]) &
        (processed_da[actual_lat_coord] <= lat_bounds[1]) &
        (processed_da[actual_lon_coord] >= lon_bounds_180[0]) &
        (processed_da[actual_lon_coord] <= lon_bounds_180[1])
    )
    selected_region = processed_da.where(mask, drop=True)

    if not selected_region.notnull().any(): return None
    
    spatial_dims_to_reduce = []
    # Prefer actual lat/lon coordinate names if they are dimensions
    if actual_lat_coord in selected_region.dims: spatial_dims_to_reduce.append(actual_lat_coord)
    if actual_lon_coord in selected_region.dims: spatial_dims_to_reduce.append(actual_lon_coord)

    if len(spatial_dims_to_reduce) < 2:
        # Fallback to other potential spatial dimension names
        potential_spatial_dims = ['x', 'y', 'rlat', 'rlon', 'i', 'j', 'nlat', 'nlon', 'cols', 'rows']
        found_dims = [dim for dim in selected_region.dims if dim.lower() in potential_spatial_dims or dim in potential_spatial_dims]
        for d in found_dims:
            if d not in spatial_dims_to_reduce and len(spatial_dims_to_reduce) < 2:
                spatial_dims_to_reduce.append(d)
    
    if len(spatial_dims_to_reduce) == 0 and selected_region.ndim > 1 and 'time' in selected_region.dims:
        non_time_dims = [d for d in selected_region.dims if 'time' not in d.lower()]
        spatial_dims_to_reduce = non_time_dims[:2]

    if len(spatial_dims_to_reduce) > 0:
        try: 
            return selected_region.mean(dim=spatial_dims_to_reduce, skipna=True)
        except Exception as e:
            print(f"Error during spatial mean calculation for {getattr(data_array, 'name', 'unknown_array')}: {e}. Dims were {spatial_dims_to_reduce}")
            return None
    elif 'time' in selected_region.dims and selected_region.ndim == 1:
        return selected_region
    else:
        print(f"Warning: Could not determine spatial dimensions to reduce for {getattr(data_array, 'name', 'unknown_array')}. Available dims: {list(selected_region.dims)}")
        return None

def plot_soil_panels(ax_soil_clim, ax_soil_box):
    """Plot Soil Moisture climatology (left) and seasonal amplitude boxplot (right) on given axes."""
    print(">>> Entering plot_soil_panels")
    
    # Dictionary to store maximum values and months for each dataset
    max_soil_moisture_info = {}
    # Dictionary to store minimum values and months for each dataset
    min_soil_moisture_info = {}
    # Dictionary to store model performance metrics against observations
    model_metrics = {}
    
    # --- Process observational products ---
    obs_files = sorted(glob.glob(os.path.join(DATA_DIR, 'obs_data', '*processed*.nc')))
    print(f">>> Found {len(obs_files)} observational soil moisture files")

    obs_clims = []      # list of climatology DataArrays (length 12)
    obs_amps = []       # seasonal amplitude for each product

    for obs_file in obs_files:
        try:
            ds_obs = xr.open_dataset(obs_file, decode_times=True, engine='h5netcdf')
            potential_vars = ['sm_surface', 'sm', 'SM', 'mrsos', 'soil_moisture', 'soilm']
            obs_var = next((v for v in potential_vars if v in ds_obs.variables), None)

            if obs_var is None:
                print(f">>> Could not find soil moisture variable in {os.path.basename(obs_file)}")
                ds_obs.close()
                continue

            da = ds_obs[obs_var]
            da = convert_to_mass_flux(da)
            
            # Process both spatial and pre-averaged data
            if any(d in da.dims for d in ['lat', 'lon', 'latitude', 'longitude', 'x', 'y']):
                da_reg = get_regional_mean_series(da, REGION_LAT_BOUNDS, REGION_LON_BOUNDS_180)
            else:
                da_reg = da

            if da_reg is None or 'time' not in da_reg.dims:
                print(f">>> Skipping {os.path.basename(obs_file)} – could not derive regional mean time series")
                ds_obs.close()
                continue

            clim = da_reg.groupby('time.month').mean(dim='time', skipna=True)
            if clim.month.size == 12:
                obs_clims.append(clim)
                amp_val = float((clim.max() - clim.min()).item())
                obs_amps.append(amp_val)
                print(f">>> Added climatology from {os.path.basename(obs_file)} (amp={amp_val:.3f})")
                
                # Track max value and month for individual obs product
                max_idx = clim.argmax().item()
                max_month = int(clim.month[max_idx].item())
                max_value = float(clim.max().item())
                max_soil_moisture_info[f"OBS_{os.path.basename(obs_file)}"] = {
                    'max_value': max_value,
                    'max_month': max_month,
                    'max_month_name': MONTH_NAMES[max_month-1]
                }
                # Track min value and month for individual obs product
                min_idx = clim.argmin().item()
                min_month = int(clim.month[min_idx].item())
                min_value = float(clim.min().item())
                min_soil_moisture_info[f"OBS_{os.path.basename(obs_file)}"] = {
                    'min_value': min_value,
                    'min_month': min_month,
                    'min_month_name': MONTH_NAMES[min_month-1]
                }
            else:
                print(f">>> {os.path.basename(obs_file)} climatology does not have 12 months – skipping")

            ds_obs.close()
        except Exception as e:
            print(f">>> Error processing observational file {os.path.basename(obs_file)}: {e}")

    # Compute multi-product mean and std shading if at least 2 products
    soil_legend_handles_info = []
    all_soil_seasonal_amplitudes = {}

    obs_reference = None  # to be filled with multi-product mean values

    if obs_clims:
        cat_obs = xr.concat(obs_clims, dim='product')
        mean_obs = cat_obs.mean(dim='product', skipna=True)
        std_obs = cat_obs.std(dim='product', skipna=True)
        ln_obs, = ax_soil_clim.plot(mean_obs['month'], mean_obs, color='black', linestyle='--', linewidth=3.0)
        sh_obs = ax_soil_clim.fill_between(mean_obs['month'], (mean_obs - std_obs), (mean_obs + std_obs),
                                             color='grey', alpha=0.3)
        soil_legend_handles_info.append(((sh_obs, ln_obs), f"Observations (n={cat_obs.sizes['product']})"))

        obs_reference = mean_obs.values  # use mean climatology for skill metrics
        # store amplitudes for boxplot (one per product)
        all_soil_seasonal_amplitudes['Observations'] = obs_amps
        
        # Track max for multi-product mean
        max_idx = mean_obs.argmax().item()
        max_month = int(mean_obs.month[max_idx].item())
        max_value = float(mean_obs.max().item())
        max_soil_moisture_info['Observations_Multi_Product_Mean'] = {
            'max_value': max_value,
            'max_month': max_month,
            'max_month_name': MONTH_NAMES[max_month-1]
        }
        # Track min for multi-product mean
        min_idx = mean_obs.argmin().item()
        min_month = int(mean_obs.month[min_idx].item())
        min_value = float(mean_obs.min().item())
        min_soil_moisture_info['Observations_Multi_Product_Mean'] = {
            'min_value': min_value,
            'min_month': min_month,
            'min_month_name': MONTH_NAMES[min_month-1]
        }
    else:
        print(">>> No valid observational climatologies were found – proceeding without observations")
        obs_reference = None

    # --- Process model ensembles ---
    for soil_key in SOIL_ENSEMBLE_ORDER:
        print(f">>> Processing soil ensemble key: {soil_key}")
        soil_info = SOIL_ENSEMBLE_DEFINITIONS[soil_key]
        soil_color = PLOT_COLORS.get(soil_info['color_key'], 'gray')
        soil_label = soil_info['label']
        
        try:
            print(f">>> Opening soil moisture file: {soil_info['path']}")
            ds_soil = xr.open_dataset(soil_info['path'], decode_times=True, engine='h5netcdf')
            
            if soil_info['var'] not in ds_soil:
                print(f">>> Variable {soil_info['var']} not found in {soil_info['path']}")
                ds_soil.close()
                continue
                
            print(f">>> Opened soil moisture file for key: {soil_key}")
            da = ds_soil[soil_info['var']]
            current_ampls = []
            
            # Processing for time series - assume already regional mean
            regional_ts = da
            
            # Filter CMIP6 historical data to 1980-2014 period (matches other figures)
            if 'CMIP6' in soil_key and 'historical' in soil_info['path']:
                print(f">>> Filtering CMIP6 historical data to {HIST_YEARS[0]}-{HIST_YEARS[1]}")
                if 'time' in regional_ts.dims:
                    regional_ts = regional_ts.sel(time=(regional_ts['time.year'] >= HIST_YEARS[0]) & 
                                                  (regional_ts['time.year'] <= HIST_YEARS[1]))
                    print(f">>> Filtered time range: {int(regional_ts['time.year'].min().item())} to {int(regional_ts['time.year'].max().item())}")
                
            clims = []
            if regional_ts is not None:
                if 'model' in regional_ts.dims:
                    for mid in regional_ts['model'].values:
                        mda = regional_ts.sel(model=mid)
                        clim = mda.groupby('time.month').mean(dim='time', skipna=True)
                        if clim.month.size == 12:
                            clims.append(clim)
                            amp = float((clim.max()-clim.min()).item())
                            current_ampls.append(amp)
                else:
                    clim = regional_ts.groupby('time.month').mean(dim='time', skipna=True)
                    if clim.month.size == 12:
                        clims.append(clim)
                        amp = float((clim.max()-clim.min()).item())
                        current_ampls.append(amp)
            
            if clims:
                cat = xr.concat(clims, dim='member')
                meanc = cat.mean(dim='member', skipna=True)
                stdc = cat.std(dim='member', skipna=True)
                low = (meanc-stdc).fillna(meanc)
                high = (meanc+stdc).fillna(meanc)
                
                ln, = ax_soil_clim.plot(meanc['month'], meanc, color=soil_color, linewidth=2.5)
                sh = ax_soil_clim.fill_between(meanc['month'], low, high, color=soil_color, alpha=0.2)
                
                # Compute metrics if we have a reference
                if obs_reference is not None:
                    # Debug: print the actual values being compared
                    print(f">>> Computing metrics for {soil_label}")
                    print(f">>> Model climatology shape: {meanc.values.shape}")
                    print(f">>> Obs reference shape: {obs_reference.shape}")
                    print(f">>> Model values: {meanc.values}")
                    print(f">>> Obs values: {obs_reference}")
                    
                    r2, rmse, pearson_corr = compute_metrics(meanc.values, obs_reference)
                    print(f">>> Computed R²={r2:.3f}, RMSE={rmse:.3f}, Pearson Corr={pearson_corr:.3f}")
                    model_metrics[soil_label] = {'r2': r2, 'rmse': rmse, 'pearson_corr': pearson_corr}
                    soil_legend_handles_info.append(((sh,ln), f"{soil_label}\nRMSE={rmse:.2f} kg m$^{{-2}}$"))
                else:
                    soil_legend_handles_info.append(((sh,ln), f"{soil_label}"))
                    model_metrics[soil_label] = {'r2': np.nan, 'rmse': np.nan, 'pearson_corr': np.nan}
                
                # Track max for ensemble mean
                max_idx = meanc.argmax().item()
                max_month = int(meanc.month[max_idx].item())
                max_value = float(meanc.max().item())
                max_soil_moisture_info[soil_label] = {
                    'max_value': max_value,
                    'max_month': max_month,
                    'max_month_name': MONTH_NAMES[max_month-1]
                }
                # Track min for ensemble mean
                min_idx = meanc.argmin().item()
                min_month = int(meanc.month[min_idx].item())
                min_value = float(meanc.min().item())
                min_soil_moisture_info[soil_label] = {
                    'min_value': min_value,
                    'min_month': min_month,
                    'min_month_name': MONTH_NAMES[min_month-1]
                }
            
            all_soil_seasonal_amplitudes[soil_label] = current_ampls
            ds_soil.close()
            
        except Exception as e:
            print(f">>> Error processing soil model {soil_key}: {e}")
    
    # Print summary of maximum soil moisture values
    print("\n" + "="*80)
    print("MAXIMUM MEAN CLIMATOLOGICAL SOIL MOISTURE VALUES BY DATASET")
    print("="*80)
    for dataset, info in max_soil_moisture_info.items():
        print(f"{dataset:<35}: {info['max_value']:>8.2f} kg/m² in {info['max_month_name']} (month {info['max_month']})")
    print("="*80 + "\n")
    
    # Print summary of minimum soil moisture values
    print("MINIMUM MEAN CLIMATOLOGICAL SOIL MOISTURE VALUES BY DATASET")
    print("="*80)
    for dataset, info in min_soil_moisture_info.items():
        print(f"{dataset:<35}: {info['min_value']:>8.2f} kg/m² in {info['min_month_name']} (month {info['min_month']})")
    print("="*80 + "\n")

    # Print model performance metrics
    print("\n" + "="*80)
    print("MODEL PERFORMANCE METRICS AGAINST OBSERVATIONS")
    print("="*80)
    for dataset, metrics in model_metrics.items():
        print(f"{dataset:<35}: R²={metrics['r2']:>6.2f}, RMSE={metrics['rmse']:>6.2f} kg m^-2, Pearson Corr={metrics['pearson_corr']:>6.2f}")
    print("="*80 + "\n")
    
    # Configure climate panel
    handles = [h[0] for h in soil_legend_handles_info]
    labels = [h[1] for h in soil_legend_handles_info]
    ax_soil_clim.legend(handles=handles, labels=labels, fontsize=LEGEND_FONTSIZE, 
                      handler_map={tuple: HandlerLineWithShading()}, 
                      loc='upper right', frameon=False)
    ax_soil_clim.grid(False)
    ax_soil_clim.spines['top'].set_visible(False)
    ax_soil_clim.spines['right'].set_visible(False)
    ax_soil_clim.set_xticks(np.arange(1,13))
    ax_soil_clim.set_xticklabels(MONTH_NAMES, fontsize=TICK_LABEL_FONTSIZE)
    ax_soil_clim.set_ylabel(r'Monthly Mean Soil Moisture (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    
    # Boxplot panel
    bp_data = []
    bp_labels = []
    bp_colors = []
    
    for k in SOIL_BOXPLOT_ORDER_KEYS:
        lbl = SOIL_ENSEMBLE_DEFINITIONS[k]['label']
        amps = all_soil_seasonal_amplitudes.get(lbl, [])
        if amps:
            bp_data.append(amps)
            bp_labels.append(lbl)
            bp_colors.append(PLOT_COLORS[SOIL_ENSEMBLE_DEFINITIONS[k]['color_key']])
    
    # Add observations amplitudes (may be multiple values) - this creates the histogram effect
    obs_amp_list = all_soil_seasonal_amplitudes.get('Observations', [])
    if obs_amp_list:
        bp_data.append(obs_amp_list)
        bp_labels.append('Observations')
        bp_colors.append((0, 0, 0))  # black
    
    if bp_data:
        bp = ax_soil_box.boxplot(
            bp_data,
            labels=bp_labels,
            patch_artist=True,
            widths=0.6,
            medianprops=dict(color='black', linewidth=1.5)
        )
        for i, box in enumerate(bp['boxes']):
            box.set_facecolor(bp_colors[i])
            box.set_alpha(0.7)
        
        # Add individual observation points as black "x" markers only for observations
        for i, (data_points, label) in enumerate(zip(bp_data, bp_labels)):
            if label == 'Observations':
                # Create x positions without jitter
                x_pos = [i + 1] * len(data_points)  # boxplot positions are 1-indexed
                
                # Plot individual points as black "x" markers
                ax_soil_box.scatter(x_pos, data_points, marker='x', color='black', 
                                  s=30, linewidth=1.5, zorder=10)
        
        ax_soil_box.set_xticklabels(bp_labels, rotation=25, ha='right', fontsize=TICK_LABEL_FONTSIZE)
        # Adjust x-axis limits for better spacing
        ax_soil_box.set_xlim(0.0, len(bp_labels) + 1.0)
    else:
        ax_soil_box.set_xticks([])
        ax_soil_box.set_yticks([])
    
    ax_soil_box.grid(False)
    ax_soil_box.spines['top'].set_visible(False)
    ax_soil_box.spines['right'].set_visible(False)
    ax_soil_box.set_ylabel(r'Soil Moisture Seasonal Amplitude (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    ax_soil_box.tick_params(axis='y', labelsize=TICK_LABEL_FONTSIZE)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("=== Generating Figure 2 (soil moisture panels only) ===")
    fig = plt.figure(figsize=(10.8, 5.5))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1.2], wspace=0.25)
    ax_clim = fig.add_subplot(gs[0])
    ax_box = fig.add_subplot(gs[1])
    
    # Add panel labels
    ax_clim.text(0.01, 0.98, '(a)', transform=ax_clim.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                  fontweight='bold', va='top', ha='left',
                  bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
    ax_box.text(0.02, 0.98, '(b)', transform=ax_box.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                 fontweight='bold', va='top', ha='left',
                 bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
    
    # Plot soil moisture panels
    plot_soil_panels(ax_clim, ax_box)
    
    # Adjust layout and save
    plt.subplots_adjust(left=0.07, right=0.97, top=0.92, bottom=0.1)
    
    # Save figure
    output_file = os.path.join(OUTPUT_DIR, 'figure_2.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0.1)
    print(f"Saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    main() 