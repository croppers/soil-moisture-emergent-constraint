#!/usr/bin/env python3
"""
Generate Figure S3: SWE vs SM Seasonal Amplitude Comparison
Simplified version combining maps and climatology panels

Creates a four-panel figure:
- Panel (a): Snow Seasonal Amplitude Map (45km)
- Panel (b): Soil Moisture Seasonal Amplitude Map (45km)  
- Panel (c): SWE Regional Climatology
- Panel (d): SWE Seasonal Amplitude Boxplot
"""

import os
import glob
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import warnings
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.legend_handler import HandlerTuple

# Configuration
DATA_DIR = 'data'
OUTPUT_DIR = 'output/figures_supplemental'

# Regional bounds for SWNA
REGION_LAT_BOUNDS = (32, 45)
REGION_LON_BOUNDS_180 = (-115, -100)

# Map plotting extent
PLOT_EXTENT = [-125, -100, 25, 50]

# Input file paths for maps
SNOW_AMP_DIR = os.path.join(DATA_DIR, 'seasonal_amplitude_data', 'snow')
SM_AMP_DIR = os.path.join(DATA_DIR, 'seasonal_amplitude_data', 'wus_d3')
WUS_COORD_DIR = os.path.join('..', 'model_data', 'wus_d3', 'coords')

# Input file paths for climatology
WUS_D01_SWE_TS_FILE = f'{DATA_DIR}/timeseries_data/snow/regional_timeseries_snow_d01_historical.nc'
WUS_D02_SWE_TS_FILE = f'{DATA_DIR}/timeseries_data/snow/regional_timeseries_snow_d02_historical.nc'
SWE_CLIM_FILE = f'{DATA_DIR}/snow/monthly_swe_climatologies_1980-2014.nc'

# Month names
MONTH_NAMES = [pd.Timestamp(f'2000-{m}-01').strftime('%b') for m in range(1, 13)]

# Font sizes
TITLE_FONTSIZE = 16
SUBPLOT_TITLE_FONTSIZE = 14 
LABEL_FONTSIZE = 12
TICK_LABEL_FONTSIZE = 11
LEGEND_FONTSIZE = 10
PANEL_LETTER_FONTSIZE = 14

# Colors (matching original project)
PLOT_COLORS = {
    'wus_d3_45km': (0/255, 158/255, 115/255),     # Bluish green
    'wus_d3_9km': (86/255, 180/255, 233/255),    # Sky blue
    'cmip6_swe': (204/255, 121/255, 167/255),    # Reddish purple
    'snodas': (0, 0, 0)                           # Black
}

# Map colormaps
CMAP_SNOW = 'Blues'
CMAP_SM = 'YlOrBr_r'

# Custom legend handler for line with shading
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
    """Compute R² and RMSE between predicted and reference values."""
    ss_res = np.sum((ref - pred) ** 2)
    ss_tot = np.sum((ref - np.mean(ref)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else np.nan
    rmse = np.sqrt(np.mean((pred - ref) ** 2))
    return r2, rmse

def load_coordinates(domain):
    """Load lat/lon coordinates for a given WUS-D3 domain."""
    try:
        lat = np.load(os.path.join(WUS_COORD_DIR, f'lat_values_{domain}.npy'))
        lon = np.load(os.path.join(WUS_COORD_DIR, f'lon_values_{domain}.npy'))
        return lat, lon
    except FileNotFoundError:
        print(f"Error: Coordinate files not found for domain {domain}.")
        return None, None

def plot_spatial_map(ax, data_array, lats, lons, title, cmap, cbar_label, vmin=None, vmax=None):
    """Helper function to plot a single spatial map on a given axis."""
    if data_array is None or lats is None or lons is None:
        ax.text(0.5, 0.5, 'Data or Coords\nNot Available', ha='center', va='center', 
                transform=ax.transAxes, fontsize=9)
        ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.6)
        ax.set_title(title, fontsize=SUBPLOT_TITLE_FONTSIZE)
        return

    try:
        # Ensure data is 2D before plotting
        if data_array.ndim > 2:
            print(f"Warning: Data for '{title}' has more than 2 dimensions. Attempting to squeeze.")
            data_array = data_array.squeeze()
            if data_array.ndim != 2:
                raise ValueError(f"Could not reduce data to 2 dimensions.")
                 
        mesh = ax.pcolormesh(lons, lats, data_array.data, cmap=cmap, 
                             vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), shading='auto')
    except Exception as ex:
        print(f"Plotting error for {title}: {ex}")
        ax.text(0.5, 0.5, 'Plotting Error', ha='center', va='center', 
                transform=ax.transAxes, fontsize=9)
        ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
        ax.coastlines()
        ax.add_feature(cfeature.BORDERS)
        ax.set_title(title, fontsize=SUBPLOT_TITLE_FONTSIZE)
        return
        
    ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.6, edgecolor='dimgray')
    ax.add_feature(cfeature.STATES, linestyle='-', linewidth=0.4, edgecolor='gray')
    ax.set_title(title, fontsize=SUBPLOT_TITLE_FONTSIZE)
    
    cbar = plt.colorbar(mesh, ax=ax, orientation='vertical', pad=0.01, aspect=25, shrink=0.8)
    # Split the label into two lines
    if 'Snow' in cbar_label:
        cbar.set_label('Snow Water Equivalent\nSeasonal Amplitude (kg m$^{-2}$)', size=LABEL_FONTSIZE)
    elif 'Soil Moisture' in cbar_label:
        cbar.set_label('Soil Moisture\nSeasonal Amplitude (kg m$^{-2}$)', size=LABEL_FONTSIZE)
    else:
        cbar.set_label(cbar_label, size=LABEL_FONTSIZE)
    cbar.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)

def plot_map_panels(ax_snow, ax_sm):
    """Plot seasonal amplitude maps for snow and soil moisture."""
    print("Processing seasonal amplitude maps...")
    
    # Use d01 (45km) domain for both panels
    domain_45km = 'd01'
    lats_45km, lons_45km = load_coordinates(domain_45km)
    
    if lats_45km is None:
        plot_spatial_map(ax_snow, None, None, None, '', 
                        CMAP_SNOW, 'Snow Water Equiv. Seas. Amp. (kg m$^{-2}$)')
        plot_spatial_map(ax_sm, None, None, None, '', 
                        CMAP_SM, 'Soil Moisture Seas. Amp. (kg m$^{-2}$)')
    else:
        # Load Snow amplitude data (MMM) for 45km - Panel (a)
        snow_amp_data_45km = None
        snow_file_45km = os.path.join(SNOW_AMP_DIR, f'mmm_seasonal_amplitude_snow_{domain_45km}.nc')
        try:
            with xr.open_dataset(snow_file_45km, engine='h5netcdf') as ds_snow:
                snow_amp_data_45km = ds_snow['mmm_snow_seasonal_amplitude']
            print(f"Loaded MMM snow amplitude for {domain_45km} from {snow_file_45km}")
        except FileNotFoundError:
            print(f"Error: MMM Snow amplitude file not found: {snow_file_45km}")
        except Exception as e:
            print(f"Error loading MMM snow data for {domain_45km}: {e}")
        
        # Determine color range for 45km snow
        vmin_snow_45km, vmax_snow_45km = 0, None
        if snow_amp_data_45km is not None:
            vmax_snow_45km = np.nanpercentile(snow_amp_data_45km.data, 98) if snow_amp_data_45km.notnull().any() else None
            if vmax_snow_45km is not None and vmax_snow_45km <= 0:
                vmax_snow_45km = None

        plot_spatial_map(ax_snow, snow_amp_data_45km, lats_45km, lons_45km, 
                         '', 
                         CMAP_SNOW, 'Snow Water Equiv. Seas. Amp. (kg m$^{-2}$)', vmin=vmin_snow_45km, vmax=vmax_snow_45km)
        
        # Load Soil Moisture amplitude data (MMM) for 45km - Panel (b)
        sm_amp_data_45km = None
        sm_file_45km = os.path.join(SM_AMP_DIR, f'mmm_seasonal_amplitude_sm_{domain_45km}.nc')
        try:
            with xr.open_dataset(sm_file_45km, engine='h5netcdf') as ds_sm:
                # Try different possible variable names
                possible_vars = ['mmm_sm_seasonal_amplitude', 'mmm_soil_moisture_seasonal_amplitude', 
                                'seasonal_amplitude', 'sm_seasonal_amplitude']
                sm_var = None
                for var in possible_vars:
                    if var in ds_sm.data_vars:
                        sm_var = var
                        break
                if sm_var is None:
                    # If no match, use first data variable
                    sm_var = list(ds_sm.data_vars)[0]
                sm_amp_data_45km = ds_sm[sm_var]
            print(f"Loaded MMM soil moisture amplitude for {domain_45km} from {sm_file_45km}")
        except FileNotFoundError:
            print(f"Error: MMM Soil Moisture amplitude file not found: {sm_file_45km}")
        except Exception as e:
            print(f"Error loading MMM soil moisture data for {domain_45km}: {e}")

        # Determine color range for 45km soil moisture
        vmin_sm_45km, vmax_sm_45km = 0, None
        if sm_amp_data_45km is not None:
            vmax_sm_45km = np.nanpercentile(sm_amp_data_45km.data, 98) if sm_amp_data_45km.notnull().any() else None
            if vmax_sm_45km is not None and vmax_sm_45km <= 0:
                vmax_sm_45km = None

        plot_spatial_map(ax_sm, sm_amp_data_45km, lats_45km, lons_45km, 
                         '', 
                         CMAP_SM, 'Soil Moisture Seas. Amp. (kg m$^{-2}$)', vmin=vmin_sm_45km, vmax=vmax_sm_45km)

def process_timeseries_data(file_path, var_name):
    """Process timeseries data and compute monthly climatologies."""
    try:
        if not os.path.exists(file_path):
            print(f"Warning: File not found: {file_path}")
            return None, []
        
        ds = xr.open_dataset(file_path, decode_times=True, engine='h5netcdf')
        if var_name not in ds:
            print(f"Warning: Variable {var_name} not found in {file_path}")
            ds.close()
            return None, []
        
        da = ds[var_name]
        clims = []
        amplitudes = []
        
        if 'model' in da.dims:
            for model in da.model.values:
                model_ts = da.sel(model=model)
                clim = model_ts.groupby('time.month').mean(dim='time', skipna=True)
                if clim.month.size == 12:
                    clims.append(clim)
                    amp = float((clim.max() - clim.min()).item())
                    amplitudes.append(amp)
        else:
            clim = da.groupby('time.month').mean(dim='time', skipna=True)
            if clim.month.size == 12:
                clims.append(clim)
                amp = float((clim.max() - clim.min()).item())
                amplitudes.append(amp)
        
        ds.close()
        
        if clims:
            ensemble_clim = xr.concat(clims, dim='member')
            return ensemble_clim, amplitudes
        else:
            return None, []
            
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None, []

def plot_swe_panels(ax_swe_clim, ax_swe_box):
    """Plot SWE climatology and seasonal amplitude boxplot."""
    print("Processing SWE data...")
    
    legend_handles = []
    swe_amplitudes = {}
    
    # Load SWE climatology file
    try:
        ds_swe_clim = xr.open_dataset(SWE_CLIM_FILE, decode_times=False, engine='h5netcdf')
        snodas_clim_ref = ds_swe_clim['snw_climatology'].sel(model='SNODAS').values
    except Exception as e:
        print(f"Error loading SWE climatology file: {e}")
        return
    
    # Process WUS-D3 SWE time series - only 45km (remove 9km)
    wus_models = {
        'WUS-D3': (WUS_D01_SWE_TS_FILE, 'wus_d3_45km'),
    }
    
    for label, (file_path, color_key) in wus_models.items():
        ensemble_clim, amplitudes = process_timeseries_data(file_path, 'regional_mean_swe')
        
        if ensemble_clim is not None:
            meanc = ensemble_clim.mean(dim='member', skipna=True)
            stdc = ensemble_clim.std(dim='member', skipna=True)
            low = (meanc - stdc).fillna(meanc)
            high = (meanc + stdc).fillna(meanc)
            
            color = PLOT_COLORS[color_key]
            ln, = ax_swe_clim.plot(meanc['month'], meanc, color=color, linewidth=2.5)
            sh = ax_swe_clim.fill_between(meanc['month'], low, high, color=color, alpha=0.2)
            
            _, rmse = compute_metrics(meanc.values, snodas_clim_ref)
            legend_handles.append(((sh, ln), f"{label}\nRMSE={rmse:.2f}"))
            swe_amplitudes[label] = amplitudes
    
    # Process CMIP6 SWE ensemble from climatology file
    try:
        cmip6_data = ds_swe_clim['snw_climatology'].sel(model=ds_swe_clim.model != 'SNODAS')
        meanc = cmip6_data.mean(dim='model')
        stdc = cmip6_data.std(dim='model')
        low = (meanc - stdc).fillna(meanc)
        high = (meanc + stdc).fillna(meanc)
        
        color = PLOT_COLORS['cmip6_swe']
        ln, = ax_swe_clim.plot(meanc['month'], meanc, color=color, linewidth=2.5)
        sh = ax_swe_clim.fill_between(meanc['month'], low, high, color=color, alpha=0.2)
        
        _, rmse = compute_metrics(meanc.values, snodas_clim_ref)
        legend_handles.append(((sh, ln), f"CMIP6 SWE\nRMSE={rmse:.2f}"))
        
        amps = (cmip6_data.max(dim='month') - cmip6_data.min(dim='month')).dropna(dim='model').values
        swe_amplitudes['CMIP6 SWE'] = list(amps)
    except Exception as e:
        print(f"Error processing CMIP6 SWE: {e}")
    
    # Process SNODAS
    try:
        snodas_data = ds_swe_clim['snw_climatology'].sel(model='SNODAS')
        ln, = ax_swe_clim.plot(snodas_data['month'], snodas_data, color=PLOT_COLORS['snodas'], 
                              linestyle='--', linewidth=2.5)
        legend_handles.append((ln, 'SNODAS'))
        
        amp = float((snodas_data.max() - snodas_data.min()).item())
        swe_amplitudes['SNODAS'] = [amp]
    except Exception as e:
        print(f"Error processing SNODAS: {e}")
    
    ds_swe_clim.close()
    
    # Configure climatology panel
    if legend_handles:
        handles = [h[0] for h in legend_handles]
        labels = [h[1] for h in legend_handles]
        ax_swe_clim.legend(handles=handles, labels=labels, fontsize=LEGEND_FONTSIZE,
                          handler_map={tuple: HandlerLineWithShading()}, loc='upper right')
    
    ax_swe_clim.grid(False)
    ax_swe_clim.spines['top'].set_visible(False)
    ax_swe_clim.spines['right'].set_visible(False)
    ax_swe_clim.set_xticks(np.arange(1, 13))
    ax_swe_clim.set_xticklabels(MONTH_NAMES, fontsize=TICK_LABEL_FONTSIZE)
    ax_swe_clim.set_ylabel('Snow Water Equivalent\nSeasonal Amplitude (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    ax_swe_clim.set_title('', fontsize=SUBPLOT_TITLE_FONTSIZE)
    ax_swe_clim.set_ylim(-5, 80)
    
    # Create boxplot
    bp_data = []
    bp_labels = []
    bp_colors = []
    
    boxplot_order = ['CMIP6 SWE', 'WUS-D3', 'SNODAS']
    for label in boxplot_order:
        if label in swe_amplitudes and swe_amplitudes[label]:
            bp_data.append(swe_amplitudes[label])
            bp_labels.append(label)
            if label == 'SNODAS':
                bp_colors.append(PLOT_COLORS['snodas'])
            else:
                color_map = {
                    'CMIP6 SWE': 'cmip6_swe',
                    'WUS-D3': 'wus_d3_45km',
                }
                bp_colors.append(PLOT_COLORS[color_map[label]])
    
    if bp_data:
        bp = ax_swe_box.boxplot(bp_data, tick_labels=bp_labels, patch_artist=True,
                               widths=0.6, medianprops=dict(color='black', linewidth=1.5))
        for i, box in enumerate(bp['boxes']):
            box.set_facecolor(bp_colors[i])
            box.set_alpha(0.7)
        
        # Add individual point for SNODAS if present
        if 'SNODAS' in bp_labels:
            idx = bp_labels.index('SNODAS') + 1
            snodas_val = swe_amplitudes['SNODAS'][0]
            ax_swe_box.plot(idx, snodas_val, 'o', color='black', markersize=8, zorder=10)
        
        ax_swe_box.set_xticklabels(bp_labels, rotation=15, ha='right', 
                                  fontsize=TICK_LABEL_FONTSIZE-1)
    
    ax_swe_box.grid(False)
    ax_swe_box.spines['top'].set_visible(False)
    ax_swe_box.spines['right'].set_visible(False)
    ax_swe_box.set_ylabel(r'SWE Seasonal Amplitude (kg m$^{-2}$)', fontsize=LABEL_FONTSIZE)
    ax_swe_box.set_title('', fontsize=SUBPLOT_TITLE_FONTSIZE)
    ax_swe_box.tick_params(axis='y', labelsize=TICK_LABEL_FONTSIZE)
    ax_swe_box.set_ylim(0, 105)

def main():
    """Generate Figure S2 with four panels."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("Generating Figure S2: SWE vs SM Seasonal Amplitude Comparison...")
    
    # Create figure with 2x2 grid - increased size and reduced whitespace
    fig = plt.figure(figsize=(16, 12))  # Increased from (14, 10)
    gs = gridspec.GridSpec(2, 2, figure=fig, 
                          height_ratios=[1.2, 1],  # Made top row slightly taller
                          width_ratios=[1, 1],
                          hspace=0.15,  # Reduced from 0.2
                          wspace=0.15)  # Reduced from 0.25
    
    # Create subplots - maps on top, climatology on bottom
    ax_snow_map = fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree())
    ax_sm_map = fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
    ax_swe_clim = fig.add_subplot(gs[1, 0])
    ax_swe_box = fig.add_subplot(gs[1, 1])
    
    # Plot panels
    plot_map_panels(ax_snow_map, ax_sm_map)
    plot_swe_panels(ax_swe_clim, ax_swe_box)
    
    # Add panel labels inside the plots
    ax_snow_map.text(0.02, 0.95, '(a)', transform=ax_snow_map.transAxes, 
                     fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', 
                     bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
    ax_sm_map.text(0.02, 0.95, '(b)', transform=ax_sm_map.transAxes, 
                   fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', 
                   bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
    ax_swe_clim.text(0.02, 0.95, '(c)', transform=ax_swe_clim.transAxes, 
                     fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', 
                     bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
    ax_swe_box.text(0.02, 0.95, '(d)', transform=ax_swe_box.transAxes, 
                    fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', 
                    bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))

    # Save figure with tight layout
    output_file = os.path.join(OUTPUT_DIR, 'figure_s3.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0.1)  # Reduced padding
    print(f"Saved Figure S3: {output_file}")
    
    plt.close(fig)
    print("Figure S2 generation complete.")

if __name__ == '__main__':
    main() 