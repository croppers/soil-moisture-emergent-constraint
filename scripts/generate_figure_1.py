#!/usr/bin/env python3
"""
Simplified script to generate Figure 1: Spatial Percentage Change Summary
"""

import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import seaborn as sns

# Configuration
DATA_DIR = 'data/percentage_change_data'
OUTPUT_DIR = 'output/figures'
PLOT_EXTENT = [-125, -95, 25, 50]  # WUS focus region
REGION_BOX_COORDS = {'lat_min': 32, 'lat_max': 45, 'lon_min': -115, 'lon_max': -100}

# Regional coordinates for labeling (with small offsets to avoid coastlines)
REGIONAL_LABELS = {
    'Colorado Plateau': {'lat': 37.0, 'lon': -109.5, 'letter': 'CP', 'dx': -0.6, 'dy': 0.5},
    'New Mexico': {'lat': 34.5, 'lon': -106.0, 'letter': 'NM', 'dx': 0.4, 'dy': -0.2},
    'Pacific coast': {'lat': 36.0, 'lon': -122.0, 'letter': 'PC', 'dx': 0.6, 'dy': 0.2},
    'Mojave Desert': {'lat': 34.5, 'lon': -116.0, 'letter': 'MD', 'dx': 0.3, 'dy': -0.3},
    'Sonoran Desert': {'lat': 32.5, 'lon': -112.0, 'letter': 'SD', 'dx': 0.3, 'dy': -0.4},
    'Rocky Mountain range': {'lat': 42.5, 'lon': -110.0, 'letter': 'RM', 'dx': 0.3, 'dy': 0.4}
}

# Data files
CMIP6_FILE = f'{DATA_DIR}/cmip6/pct_change_1x1deg.nc'
WUS_D01_FILE = f'{DATA_DIR}/wus_d3/pct_change_d01.nc'

# Colormaps and styling to match original
MEAN_CMAP = 'BrBG'    # Brown (negative) to Green (positive)
STD_CMAP = 'Oranges'  # Standard deviation

# Font sizes (increased from original)
TITLE_FONTSIZE = 16  # was 14
LABEL_FONTSIZE = 14  # was 12
PANEL_LETTER_FONTSIZE = 16  # was 14
TICK_LABEL_FONTSIZE = 13  # was 11
CBAR_LABEL_FONTSIZE = 14  # was 12
REGION_LABEL_FONTSIZE = 12  # new for regional labels

def load_and_compute_stats(file_path, var_name='sm_pct_change'):
    """Load data and compute mean and std dev across models"""
    try:
        ds = xr.open_dataset(file_path, engine='h5netcdf')
        data = ds[var_name]
        
        # Handle coordinate transformations
        if 'lat2d' in data.dims and 'lon2d' in data.dims:
            data = data.rename({'lat2d': 'lat', 'lon2d': 'lon'})
        if 'latitude' in data.coords and 'longitude' in data.coords:
            data = data.rename({'latitude': 'lat', 'longitude': 'lon'})
        
        # Convert longitude to -180 to 180 if needed
        if 'lon' in data.coords and np.any(data.lon > 180):
            data = data.assign_coords(lon=(((data.lon + 180) % 360) - 180))
            data = data.sortby('lon')
        
        mean_data = data.mean(dim='model', skipna=True)
        std_data = data.std(dim='model', skipna=True)
        return mean_data, std_data, data
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None, None, None

def plot_map_panel(ax, data_array, title, cmap, cbar_label, vmin=None, vmax=None, 
                   is_std_dev=False, panel_letter='', is_first_column=False, is_second_row=False,
                   add_region_labels=False):
    """Helper function to plot a single map panel with exact original styling."""
    if data_array is None:
        ax.text(0.5, 0.5, 'Data not available', horizontalalignment='center', 
               verticalalignment='center', transform=ax.transAxes, fontsize=LABEL_FONTSIZE)
        ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=1)
        if panel_letter:
            ax.text(0.02, 0.95, panel_letter, transform=ax.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
                   fontweight='bold', va='top', ha='left',
                   bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2), zorder=10)
        ax.set_xticks([])
        ax.set_yticks([])
        return None

    if vmin is None: 
        vmin = data_array.min().item() if not is_std_dev else 0
    if vmax is None: 
        vmax = data_array.max().item()
    
    if np.isnan(vmin) or np.isnan(vmax) or vmin == vmax:
        if vmin == vmax and not np.isnan(vmin): 
            vmin = vmin - 0.1 if vmin != 0 else -0.1
            vmax = vmax + 0.1 if vmax != 0 else 0.1
        else: 
            vmin = -1 if not is_std_dev else 0
            vmax = 1

    # Plot with exact original method
    mesh = data_array.plot.pcolormesh(
        ax=ax, x='lon', y='lat', cmap=cmap, 
        vmin=vmin, vmax=vmax, transform=ccrs.PlateCarree(), add_colorbar=False, zorder=2,
        shading='auto'
    )

    ax.set_extent(PLOT_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8, zorder=3)
    ax.add_feature(cfeature.BORDERS, linestyle='-', linewidth=0.7, edgecolor='dimgray', zorder=3)
    ax.add_feature(cfeature.STATES, linestyle='-', linewidth=0.5, edgecolor='dimgray', zorder=3)
    ax.add_feature(cfeature.OCEAN, facecolor='white', edgecolor='gray', linewidth=0.5, zorder=4)
    ax.add_feature(cfeature.LAND, facecolor='none', edgecolor='none', zorder=1)

    # Add region box
    rect = mpatches.Rectangle((REGION_BOX_COORDS['lon_min'], REGION_BOX_COORDS['lat_min']), 
                              REGION_BOX_COORDS['lon_max'] - REGION_BOX_COORDS['lon_min'], 
                              REGION_BOX_COORDS['lat_max'] - REGION_BOX_COORDS['lat_min'],
                              fill=False, edgecolor='black', linewidth=1.5, 
                              transform=ccrs.PlateCarree(), zorder=5)
    ax.add_patch(rect)

    # Add latitude labels to first column only
    if is_first_column:
        lat_ticks = np.arange(30, 51, 5)
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        ax.set_yticklabels([f"{int(lat)}°N" for lat in lat_ticks], fontsize=TICK_LABEL_FONTSIZE, rotation=30)
        ax.yaxis.tick_left()
        ax.set_ylabel('')
    else:
        ax.set_yticks([])

    # Add longitude labels to second row only
    if is_second_row:
        lon_ticks = np.arange(-120, -95, 5)
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        ax.set_xticklabels([f"{int(abs(lon))}°W" for lon in lon_ticks], fontsize=TICK_LABEL_FONTSIZE, rotation=30)
        ax.xaxis.tick_bottom()
        ax.set_xlabel('')
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])
        ax.set_xlabel('')

    # Remove y-axis label text (e.g., "lat") for all panels
    ax.set_ylabel('')

    ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=1)
    if panel_letter:
        ax.text(0.02, 0.95, panel_letter, transform=ax.transAxes, fontsize=PANEL_LETTER_FONTSIZE, 
               fontweight='bold', va='top', ha='left',
               bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2), zorder=10)
    
    # Add regional labels if requested
    if add_region_labels:
        add_regional_labels(ax, REGIONAL_LABELS)
    
    return mesh

def add_regional_labels(ax, labels_dict, transform_proj=ccrs.Geodetic()):
    """Add regional labels to the map"""
    for region_name, coords in labels_dict.items():
        dx = coords.get('dx', 0.0)
        dy = coords.get('dy', 0.0)
        ax.text(coords['lon'] + dx, coords['lat'] + dy, coords['letter'], 
                transform=transform_proj, fontsize=REGION_LABEL_FONTSIZE, 
                fontweight='bold', ha='center', va='center',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='black', 
                         boxstyle='round,pad=0.3', linewidth=0.5),
                zorder=10)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load data
    print("Loading CMIP6 data...")
    cmip6_mean, cmip6_std, cmip6_data = load_and_compute_stats(CMIP6_FILE)
    
    print("Loading WUS-D3 D01 data...")
    d01_mean, d01_std, d01_data = load_and_compute_stats(WUS_D01_FILE)
    
    ensemble_keys_ordered = ['CMIP6', 'WUS-D01']

    # Create figure with layout tuned for two ensembles
    fig = plt.figure(figsize=(10.8, 10))
    num_cols = len(ensemble_keys_ordered)
    gs = gridspec.GridSpec(
        3,
        3,
        width_ratios=[1, 1, 0.06],
        height_ratios=[1, 1, 0.45],
        hspace=0.4,
        wspace=0.3
    )
    
    # Define exact original colors (Pink, Green, Blue)
    new_pink = (204/255, 121/255, 167/255)
    new_green = (0/255, 158/255, 115/255)
    new_blue = (86/255, 180/255, 233/255)
    user_colors = [new_pink, new_green, new_blue]
    
    ensemble_colors = {name: user_colors[i] for i, name in enumerate(ensemble_keys_ordered)}
    ensemble_plot_names = {'CMIP6': 'CMIP6', 'WUS-D01': 'WUS-D3'}

    # Create map axes
    map_axes = [
        [
            fig.add_subplot(gs[0, 0], projection=ccrs.PlateCarree()),
            fig.add_subplot(gs[0, 1], projection=ccrs.PlateCarree())
        ],
        [
            fig.add_subplot(gs[1, 0], projection=ccrs.PlateCarree()),
            fig.add_subplot(gs[1, 1], projection=ccrs.PlateCarree())
        ]
    ]
    mean_cbar_ax = fig.add_subplot(gs[0, 2])
    std_cbar_ax = fig.add_subplot(gs[1, 2])
    boxplot_ax = fig.add_subplot(gs[2, :2])
    fig.add_subplot(gs[2, 2]).axis('off')

    # Shared colour limits derived from ensemble distributions
    mean_vmin, mean_vmax = -20, 20
    std_vmin, std_vmax = 0, 10
    mean_arrays = [arr for arr in (cmip6_mean, d01_mean) if arr is not None]
    if mean_arrays:
        mean_vals = np.concatenate([arr.values.ravel() for arr in mean_arrays])
        mean_vals = mean_vals[~np.isnan(mean_vals)]
        if mean_vals.size:
            low_p = np.nanpercentile(mean_vals, 2)
            high_p = np.nanpercentile(mean_vals, 98)
            max_abs = max(abs(low_p), abs(high_p))
            mean_vmin, mean_vmax = -max_abs, max_abs
    # Keep std_vmax fixed at 10 (don't override with dynamic calculation)
    std_vmin = 0.0
    std_vmax = 10.0

    panel_letters = [f"({chr(97 + i)})" for i in range(2 * num_cols)]
    
    # Plot means (top row)
    meshes_mean = []
    datasets = [cmip6_mean, d01_mean]
    for j, (data, key) in enumerate(zip(datasets, ensemble_keys_ordered)):
        ax_mean = map_axes[0][j]
        title_mean = f"{ensemble_plot_names[key]}\nMean Change ($\mu$)"
        mesh_m = plot_map_panel(ax_mean, data, title_mean, MEAN_CMAP, '% Change', 
                                vmin=mean_vmin, vmax=mean_vmax, panel_letter=panel_letters[j],
                                is_first_column=(j==0), is_second_row=False, add_region_labels=True)
        if mesh_m: 
            meshes_mean.append(mesh_m)
    
    # Plot std devs (bottom row)
    meshes_std = []
    datasets_std = [cmip6_std, d01_std]
    for j, (data, key) in enumerate(zip(datasets_std, ensemble_keys_ordered)):
        ax_std = map_axes[1][j]
        title_std = f"{ensemble_plot_names[key]}\nSpread ($\sigma$)"
        mesh_s = plot_map_panel(ax_std, data, title_std, STD_CMAP, '% Change SD', 
                                vmin=std_vmin, vmax=std_vmax, is_std_dev=True, 
                                panel_letter=panel_letters[j + num_cols],
                                is_first_column=(j==0), is_second_row=True, add_region_labels=True)
        if mesh_s: 
            meshes_std.append(mesh_s)

    # Compute regional means for boxplot
    regional_box_pct_changes = {}
    all_data = [('CMIP6', cmip6_data), ('WUS-D01', d01_data)]
    
    for key, data in all_data:
        if data is not None:
            try:
                if data.lon.ndim == 2:  # 2D coordinates
                    region_mask = (
                        (data.lat >= REGION_BOX_COORDS['lat_min']) &
                        (data.lat <= REGION_BOX_COORDS['lat_max']) &
                        (data.lon >= REGION_BOX_COORDS['lon_min']) &
                        (data.lon <= REGION_BOX_COORDS['lon_max'])
                    )
                    selected_for_box = data.where(region_mask, drop=False)
                else:  # 1D coordinates
                    selected_for_box = data.sel(
                        lat=slice(REGION_BOX_COORDS['lat_min'], REGION_BOX_COORDS['lat_max']),
                        lon=slice(REGION_BOX_COORDS['lon_min'], REGION_BOX_COORDS['lon_max'])
                    )
                
                model_regional_means = selected_for_box.mean(dim=['lat', 'lon'], skipna=True)
                regional_box_pct_changes[key] = model_regional_means.dropna(dim='model').data
            except Exception as e:
                print(f"Error computing regional means for {key}: {e}")
                regional_box_pct_changes[key] = np.array([])
        else:
            regional_box_pct_changes[key] = np.array([])

    # Create boxplot
    boxplot_data_list = [regional_box_pct_changes[key] for key in ensemble_keys_ordered 
                        if key in regional_box_pct_changes and regional_box_pct_changes[key].size > 0]
    boxplot_labels = [ensemble_plot_names[key] for key in ensemble_keys_ordered 
                     if key in regional_box_pct_changes and regional_box_pct_changes[key].size > 0]

    if boxplot_data_list:
        bp = boxplot_ax.boxplot(
            boxplot_data_list,
            labels=boxplot_labels,
            patch_artist=True,
            widths=0.6,
            vert=False
        )
        
        # Color boxes with original colors
        valid_ensemble_keys = [key for key in ensemble_keys_ordered 
                              if key in regional_box_pct_changes and regional_box_pct_changes[key].size > 0]
        for i, patch in enumerate(bp['boxes']):
            current_ensemble_key = valid_ensemble_keys[i]
            patch.set_facecolor(ensemble_colors[current_ensemble_key])
            patch.set_alpha(0.7)
        
        for median in bp['medians']:
            median.set_color('black')
        
        boxplot_ax.set_title("Regional (32-45N, 100-115W) Mean Percentage Change (%)", 
                           fontsize=TITLE_FONTSIZE)
        boxplot_ax.grid(True, axis='x', linestyle='--', alpha=0.7)
        boxplot_ax.tick_params(axis='y', labelsize=TICK_LABEL_FONTSIZE, labelleft=False, labelright=True)
        boxplot_ax.yaxis.set_label_position("right")
        boxplot_ax.yaxis.tick_right()
        boxplot_ax.tick_params(axis='x', labelsize=TICK_LABEL_FONTSIZE)
    else:
        boxplot_ax.text(0.5, 0.5, 'No data for box plots', ha='center', va='center', 
                       transform=boxplot_ax.transAxes, fontsize=LABEL_FONTSIZE)

    # Add panel letter (g) to boxplot
    boxplot_letter = f"({chr(97 + 2 * num_cols)})"
    boxplot_ax.text(0.02, 0.94, boxplot_letter, transform=boxplot_ax.transAxes, 
                   fontsize=PANEL_LETTER_FONTSIZE, fontweight='bold', va='top', ha='left', zorder=10)

    # Adjust layout to minimize whitespace with two columns
    fig.subplots_adjust(left=0.07, right=0.95, top=0.97, bottom=0.12)
    
    # Add colorbars adjacent to map panels
    if meshes_mean:
        cb = fig.colorbar(
            meshes_mean[0],
            cax=mean_cbar_ax,
            orientation='vertical'
        )
        cb.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        cb.set_label('Mean Percentage Change (%)', size=CBAR_LABEL_FONTSIZE)

    if meshes_std:
        cb_std = fig.colorbar(
            meshes_std[0],
            cax=std_cbar_ax,
            orientation='vertical'
        )
        cb_std.ax.tick_params(labelsize=TICK_LABEL_FONTSIZE)
        cb_std.set_label('Std. Dev. of Pct. Change (%)', size=CBAR_LABEL_FONTSIZE)

    # Save figure
    output_file = os.path.join(OUTPUT_DIR, 'figure_1.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Saved: {output_file}")
    plt.close()

if __name__ == '__main__':
    main() 