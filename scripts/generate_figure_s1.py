#!/usr/bin/env python3
"""
Generate Figure S1: Multi-panel Regional Correlation Maps
Computing correlations directly from original model data.

This script:
1. Reads original soil moisture time series data for CMIP6 and WUS-D3
2. Computes seasonal amplitude at each grid point for each model
3. Computes regional mean percentage change over SWNA region for each model
4. Correlates regional percentage change with local seasonal amplitude
5. Generates the three-panel correlation map figure

Methodology:
- Seasonal amplitude: computed at each grid point (max - min of monthly climatology)
- Percentage change: single regional mean value over SWNA (32-45N, 100-115W)
- Correlation: regional % change vs local seasonal amplitude at each grid point
"""

import os
import glob
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import warnings
from scipy import stats
import traceback

# Configuration
BASE_DIR = '..'  # Parent directory containing model_data
OUTPUT_DIR = 'output/figures_supplemental'
CORR_DATA_DIR = 'data/regional_global_correlation_data'

# WUS-D3 coordinate file paths
WUS_D3_COORDS_DIR = os.path.join(BASE_DIR, 'model_data', 'wus_d3', 'coords')

# Regional bounds for SWNA
LAT_MIN, LAT_MAX = 32, 45
LON_MIN, LON_MAX = -115, -100
LON_MIN_0_360 = (LON_MIN + 360) % 360
LON_MAX_0_360 = (LON_MAX + 360) % 360

# Plot settings
CORR_CMAP = 'RdBu_r'
CORR_VMIN = -0.8
CORR_VMAX = 0.8

# Time period definitions (matches other figures)
HIST_START, HIST_END = 1980, 2014  # Historical period
FUTURE_START, FUTURE_END = 2070, 2099  # Future period

def compute_seasonal_amplitude_gridpoint(ts_data, time_dim='time'):
    """
    Compute seasonal amplitude at each grid point from monthly time series.
    
    Args:
        ts_data: xarray DataArray with time dimension
        time_dim: name of time dimension
    
    Returns:
        xarray DataArray with seasonal amplitude at each grid point
    """
    # Ensure time coordinate has datetime-like properties
    if time_dim in ts_data.dims:
        try:
            # Try to extract month information
            # If time is already datetime-compatible
            monthly_clim = ts_data.groupby(f'{time_dim}.month').mean(time_dim)
        except (AttributeError, KeyError):
            # Fallback: create month coordinate manually
            time_vals = ts_data[time_dim].values
            
            # Extract months from time values
            if hasattr(time_vals[0], 'month'):
                months = [t.month for t in time_vals]
            else:
                try:
                    # Try converting to pandas datetime
                    pd_times = pd.to_datetime(time_vals)
                    months = pd_times.month.values
                except:
                    # Last resort: assume monthly data and create month sequence
                    n_times = len(time_vals)
                    months = [(i % 12) + 1 for i in range(n_times)]
            
            # Create a month coordinate
            ts_with_month = ts_data.assign_coords(month=(time_dim, months))
            monthly_clim = ts_with_month.groupby('month').mean(time_dim)
    else:
        raise ValueError(f"Time dimension '{time_dim}' not found in data")
    
    # Seasonal amplitude is max - min of monthly climatology at each grid point
    amplitude = monthly_clim.max('month') - monthly_clim.min('month')
    
    return amplitude

def compute_regional_percentage_change(hist_data, future_data, lat_bounds, lon_bounds, time_dim='time'):
    """
    Compute regional mean percentage change over specified region.
    
    Args:
        hist_data: xarray DataArray for historical period
        future_data: xarray DataArray for future period  
        lat_bounds: tuple of (min_lat, max_lat)
        lon_bounds: tuple of (min_lon, max_lon) in 0-360 format
        time_dim: name of time dimension
    
    Returns:
        float: regional mean percentage change
    """
    # Extract regional data
    hist_regional = extract_regional_mean(hist_data, lat_bounds, lon_bounds)
    future_regional = extract_regional_mean(future_data, lat_bounds, lon_bounds)
    
    # Compute temporal means
    hist_mean = hist_regional.mean(time_dim)
    future_mean = future_regional.mean(time_dim)
    
    # Percentage change: (future - historical) / historical * 100
    pct_change = ((future_mean - hist_mean) / hist_mean) * 100
    
    return float(pct_change.values.item()) if hasattr(pct_change.values, 'item') else float(pct_change.values)

def extract_regional_mean(data, lat_bounds, lon_bounds):
    """
    Extract regional mean from data array over specified lat/lon bounds.
    
    Args:
        data: xarray DataArray with spatial coordinates
        lat_bounds: tuple of (min_lat, max_lat)
        lon_bounds: tuple of (min_lon, max_lon)
    
    Returns:
        xarray DataArray with regional mean (spatial dimensions averaged)
    """
    # Find coordinate names
    lat_names = [name for name in ['lat', 'latitude', 'LAT', 'Latitude', 'lat2d', 'XLAT'] if name in data.coords]
    lon_names = [name for name in ['lon', 'longitude', 'LON', 'Longitude', 'lon2d', 'XLONG'] if name in data.coords]
    
    if not lat_names or not lon_names:
        raise ValueError(f"Could not find lat/lon coordinates. Available: {list(data.coords.keys())}")
    
    lat_name = lat_names[0]
    lon_name = lon_names[0]
    
    # Handle 2D coordinates (like WRF data)
    if data[lat_name].ndim == 2 and data[lon_name].ndim == 2:
        # Create mask for region
        if data[lon_name].min() >= 0 and data[lon_name].max() <= 360:
            # 0-360 longitude system
            mask = ((data[lat_name] >= lat_bounds[0]) & (data[lat_name] <= lat_bounds[1]) & 
                   (data[lon_name] >= lon_bounds[0]) & (data[lon_name] <= lon_bounds[1]))
        else:
            # -180 to 180 longitude system
            mask = ((data[lat_name] >= lat_bounds[0]) & (data[lat_name] <= lat_bounds[1]) & 
                   (data[lon_name] >= LON_MIN) & (data[lon_name] <= LON_MAX))
        
        # Apply mask and compute mean
        regional_data = data.where(mask)
        spatial_dims = list(data[lat_name].dims)
        
    else:
        # 1D coordinates
        lon_min_data = float(data[lon_name].min())
        lon_max_data = float(data[lon_name].max())
        
        if lon_min_data >= 0 and lon_max_data <= 360:
            # 0-360 system
            regional_data = data.sel({
                lat_name: slice(lat_bounds[0], lat_bounds[1]),
                lon_name: slice(lon_bounds[0], lon_bounds[1])
            })
        else:
            # -180 to 180 system
            regional_data = data.sel({
                lat_name: slice(lat_bounds[0], lat_bounds[1]),
                lon_name: slice(LON_MIN, LON_MAX)
            })
        
        spatial_dims = [lat_name, lon_name]
    
    return regional_data.mean(dim=spatial_dims, skipna=True)

def find_model_files(base_pattern, data_type="soil moisture"):
    """Find and organize model files by model name. More conservative file discovery."""
    files = glob.glob(base_pattern)
    model_files = {}
    
    for filepath in files:
        filename = os.path.basename(filepath)
        
        # Skip obvious non-model files
        if any(skip in filename.lower() for skip in ['readme', 'doc', 'test', 'grid', 'fx', 'time_mean']):
            continue
            
        # Extract model name from filename (try different conventions)
        if '_' in filename:
            # For WUS-D3: model_soil_m_monthly.nc
            # For CMIP6: variable_frequency_model_experiment_member_table_grid_time.nc
            parts = filename.split('_')
            if 'soil' in filename.lower():  # WUS-D3 pattern
                model_name = parts[0]
            elif len(parts) >= 3 and any(var in parts[0] for var in ['mrso', 'sm']):  # CMIP6 pattern
                model_name = parts[2]  # The model name is the 3rd part
            else:  # Fallback
                model_name = parts[0]
        else:
            model_name = filename.replace('.nc', '')
        
        # Clean up model name but preserve original for CMIP6
        if 'CMIP6' in data_type:
            # For CMIP6, keep the original model name structure
            clean_model_name = model_name.replace('-', '_').lower()
        else:
            # For WUS-D3, use cleaned version
            clean_model_name = model_name.replace('-', '_').lower()
        
        # Group files by model, but limit to reasonable number per model
        if clean_model_name not in model_files:
            model_files[clean_model_name] = []
        
        # Limit files per model to prevent memory issues
        if len(model_files[clean_model_name]) < 20:  # Increased limit for WUS-D3 (historical + future)
            model_files[clean_model_name].append(filepath)
    
    # Remove models with no files or suspicious single-character names
    model_files = {k: v for k, v in model_files.items() 
                   if len(v) > 0 and len(k) > 2}
    
    print(f"  Found {len(model_files)} models with {sum(len(files) for files in model_files.values())} total files")
    for model, files in list(model_files.items())[:5]:  # Show first 5
        print(f"    {model}: {len(files)} files")
    if len(model_files) > 5:
        print(f"    ... and {len(model_files) - 5} more models")
    
    return model_files

def process_model_timeseries(file_paths, model_name):
    """
    Process soil moisture time series for a single model.
    Ultra memory-efficient version that processes files in chunks and periods separately.
    
    Returns:
        tuple: (seasonal_amplitude_map, regional_pct_change_value)
    """
    try:
        print(f"    Processing {len(file_paths)} files for {model_name}")
        
        # Separate files into historical and future based on filename/path
        hist_files = []
        future_files = []
        
        for filepath in file_paths:
            filename = os.path.basename(filepath).lower()
            filepath_lower = filepath.lower()
            
            # WUS-D3 specific: check directory structure first
            if '/historical/' in filepath_lower:
                hist_files.append(filepath)
            elif '/future/' in filepath_lower:
                future_files.append(filepath)
            # CMIP6 specific: check filename patterns
            elif any(hist_key in filename for hist_key in ['historical', 'hist']):
                hist_files.append(filepath)
            elif any(fut_key in filename for fut_key in ['ssp', 'rcp', 'future']):
                future_files.append(filepath)
            else:
                # Check time range to determine period (last resort)
                try:
                    with xr.open_dataset(filepath, engine='h5netcdf') as ds:
                        if 'time' in ds.coords:
                            time_vals = ds.time.values
                            if len(time_vals) > 0:
                                # Extract year from first and last time values
                                try:
                                    if hasattr(time_vals[0], 'year'):
                                        start_year = time_vals[0].year
                                        end_year = time_vals[-1].year
                                    else:
                                        start_year = pd.Timestamp(time_vals[0]).year
                                        end_year = pd.Timestamp(time_vals[-1]).year
                                    
                                    if end_year <= 2020:  # Likely historical
                                        hist_files.append(filepath)
                                    elif start_year >= 2015:  # Likely future
                                        future_files.append(filepath)
                                    else:  # Spans both - add to both
                                        hist_files.append(filepath)
                                        future_files.append(filepath)
                                except:
                                    # Default to adding to both if uncertain
                                    hist_files.append(filepath)
                                    future_files.append(filepath)
                except:
                    # If can't open, skip
                    continue
        
        print(f"      Historical files: {len(hist_files)}, Future files: {len(future_files)}")
        
        if not hist_files or not future_files:
            print(f"    Missing historical or future files for {model_name}")
            return None, None
        
        # Process historical period
        print(f"    Processing historical period...")
        hist_data = None
        for filepath in hist_files[:5]:  # Increased from 3 to 5 files
            try:
                with xr.open_dataset(filepath, engine='h5netcdf') as ds:
                    sm_vars = [v for v in ds.data_vars if any(x in v.lower() for x in ['mrso', 'sm', 'soil_moisture', 'soilmoi', 'soil_m'])]
                    if not sm_vars:
                        continue
                    
                    sm_data = ds[sm_vars[0]]
                    
                    # Filter to historical period only
                    if 'time' in sm_data.dims:
                        try:
                            # Convert time if needed
                            time_vals = sm_data.time.values
                            if hasattr(time_vals[0], 'year'):
                                years = [t.year for t in time_vals]
                            else:
                                years = [pd.Timestamp(t).year for t in time_vals]
                            
                            # Keep only historical years
                            hist_mask = [(y >= HIST_START and y <= HIST_END) for y in years]
                            if any(hist_mask):
                                sm_hist = sm_data.isel(time=hist_mask)
                                
                                # Ensure coordinates are preserved (especially for WUS-D3 lat2d/lon2d)
                                for coord_name in ds.coords:
                                    if coord_name not in sm_hist.coords and coord_name != 'time':
                                        try:
                                            sm_hist = sm_hist.assign_coords({coord_name: ds.coords[coord_name]})
                                        except:
                                            pass
                                
                                sm_hist = sm_hist.load()
                                if hist_data is None:
                                    hist_data = sm_hist
                                else:
                                    hist_data = xr.concat([hist_data, sm_hist], dim='time')
                        except Exception as e:
                            print(f"        Error processing {os.path.basename(filepath)}: {e}")
                            continue
            except Exception as e:
                print(f"        Error opening {os.path.basename(filepath)}: {e}")
                continue
        
        # Process future period
        print(f"    Processing future period...")
        future_data = None
        for filepath in future_files[:5]:  # Increased from 3 to 5 files
            try:
                with xr.open_dataset(filepath, engine='h5netcdf') as ds:
                    sm_vars = [v for v in ds.data_vars if any(x in v.lower() for x in ['mrso', 'sm', 'soil_moisture', 'soilmoi', 'soil_m'])]
                    if not sm_vars:
                        continue
                    
                    sm_data = ds[sm_vars[0]]
                    
                    # Filter to future period only
                    if 'time' in sm_data.dims:
                        try:
                            # Convert time if needed
                            time_vals = sm_data.time.values
                            if hasattr(time_vals[0], 'year'):
                                years = [t.year for t in time_vals]
                            else:
                                years = [pd.Timestamp(t).year for t in time_vals]
                            
                            # Keep only future years
                            future_mask = [(y >= FUTURE_START and y <= FUTURE_END) for y in years]
                            if any(future_mask):
                                sm_future = sm_data.isel(time=future_mask)
                                
                                # Ensure coordinates are preserved (especially for WUS-D3 lat2d/lon2d)
                                for coord_name in ds.coords:
                                    if coord_name not in sm_future.coords and coord_name != 'time':
                                        try:
                                            sm_future = sm_future.assign_coords({coord_name: ds.coords[coord_name]})
                                        except:
                                            pass
                                
                                sm_future = sm_future.load()
                                if future_data is None:
                                    future_data = sm_future
                                else:
                                    future_data = xr.concat([future_data, sm_future], dim='time')
                        except Exception as e:
                            print(f"        Error processing {os.path.basename(filepath)}: {e}")
                            continue
            except Exception as e:
                print(f"        Error opening {os.path.basename(filepath)}: {e}")
                continue
        
        if hist_data is None or future_data is None:
            print(f"    No valid data extracted for {model_name}")
            return None, None
        
        if len(hist_data.time) == 0 or len(future_data.time) == 0:
            print(f"    Insufficient time data for {model_name} (hist: {len(hist_data.time)}, future: {len(future_data.time)})")
            return None, None
        
        print(f"    Computing seasonal amplitude...")
        # 1. Compute seasonal amplitude at each grid point (from historical period)
        seasonal_amplitude = compute_seasonal_amplitude_gridpoint(hist_data)
        
        print(f"    Computing regional percentage change...")
        # 2. Compute regional percentage change (single value)
        regional_pct_change = compute_regional_percentage_change(
            hist_data, future_data, (LAT_MIN, LAT_MAX), (LON_MIN_0_360, LON_MAX_0_360)
        )
        
        print(f"    Processed {model_name}: amplitude shape {seasonal_amplitude.shape}, pct change {regional_pct_change:.2f}%")
        
        # Clean up
        del hist_data, future_data
        
        return seasonal_amplitude, regional_pct_change
        
    except Exception as e:
        print(f"    Error processing {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def process_cmip6_data():
    """Process CMIP6 data to compute seasonal amplitudes and regional percentage changes."""
    print("Processing CMIP6 data...")
    
    # Look for CMIP6 data files - be more specific about soil moisture
    patterns = [
        os.path.join(BASE_DIR, 'model_data', 'cmip6', '*mrso*.nc'),  # Soil moisture variable
        os.path.join(BASE_DIR, 'model_data', 'cmip6', '*', '*mrso*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'cmip6', '*', '*', '*mrso*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'cmip6', '*sm*.nc'),  # Alternative
        os.path.join(BASE_DIR, 'model_data', 'cmip6', '*', '*sm*.nc')
    ]
    
    model_files = {}
    for pattern in patterns:
        print(f"  Searching pattern: {pattern}")
        found_files = find_model_files(pattern, "CMIP6")
        model_files.update(found_files)
        if model_files:
            break
    
    if not model_files:
        print("  No CMIP6 files found - trying broader search")
        # Fallback to broader search
        broader_patterns = [
            os.path.join(BASE_DIR, 'model_data', 'cmip6', '*.nc'),
            os.path.join(BASE_DIR, 'model_data', 'cmip6', '*', '*.nc')
        ]
        for pattern in broader_patterns:
            found_files = find_model_files(pattern, "CMIP6")
            model_files.update(found_files)
            if model_files:
                break
    
    if not model_files:
        print("  No CMIP6 files found")
        return {}, {}
    
    amplitudes = {}
    pct_changes = {}
    
    # Process models one at a time to manage memory
    processed_count = 0
    max_models = 25  # Increased to get all CMIP6 models
    
    for model_name, file_paths in model_files.items():
        if processed_count >= max_models:
            print(f"  Stopping after {max_models} models to manage memory")
            break
            
        print(f"  Processing CMIP6 model {processed_count + 1}/{min(len(model_files), max_models)}: {model_name}")
        amplitude, pct_change = process_model_timeseries(file_paths, model_name)
        
        if amplitude is not None and pct_change is not None:
            amplitudes[model_name] = amplitude
            pct_changes[model_name] = pct_change
            processed_count += 1
            print(f"    ✅ Success: {model_name} -> amplitude {amplitude.shape}, pct_change {pct_change:.2f}%")
        else:
            print(f"    ❌ Failed: {model_name}")
        
        # Force garbage collection
        import gc
        gc.collect()
    
    print(f"Successfully processed {len(amplitudes)} CMIP6 models")
    
    # Show model grid information for debugging
    if amplitudes:
        print(f"  Model grid sizes:")
        for model, amp in amplitudes.items():
            print(f"    {model}: {amp.shape}")
    
    return amplitudes, pct_changes

def process_wus_d3_data(resolution='d01'):
    """Process WUS-D3 data for specified resolution."""
    print(f"Processing WUS-D3 {resolution} data...")
    
    # Load coordinate arrays for this resolution
    lat_coords, lon_coords = load_wus_d3_coordinates(resolution)
    if lat_coords is None or lon_coords is None:
        print(f"  Cannot process WUS-D3 {resolution} data without coordinates")
        return {}, {}
    
    print(f"  Loaded coordinates: lat {lat_coords.shape}, lon {lon_coords.shape}")
    
    # Look for WUS-D3 data files in historical and future directories
    patterns = [
        # Look in historical and future subdirectories
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', 'historical', resolution, '*soil_m*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', 'future', resolution, '*soil_m*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', 'historical', resolution, '*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', 'future', resolution, '*.nc'),
        # Alternative patterns
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', resolution, '*sm*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', f'*{resolution}*sm*.nc'),
        os.path.join(BASE_DIR, 'model_data', 'wus_d3', '*', f'*{resolution}*sm*.nc')
    ]
    
    # Collect all files and organize by model
    all_files = []
    for pattern in patterns:
        print(f"  Searching pattern: {pattern}")
        found_files = glob.glob(pattern)
        all_files.extend(found_files)
    
    # Group files by model name, considering both historical and future
    model_files = {}
    for filepath in all_files:
        filename = os.path.basename(filepath)
        
        # Skip obvious non-model files
        if any(skip in filename.lower() for skip in ['readme', 'doc', 'test', 'grid', 'fx', 'time_mean']):
            continue
        
        # Extract model name from WUS-D3 filename: model_soil_m_monthly.nc
        if '_' in filename and 'soil' in filename.lower():
            model_name = filename.split('_')[0].replace('-', '_').lower()
        else:
            continue
        
        # Group files by model
        if model_name not in model_files:
            model_files[model_name] = []
        model_files[model_name].append(filepath)
    
    # Remove models with no files or suspicious names
    model_files = {k: v for k, v in model_files.items() 
                   if len(v) > 0 and len(k) > 2}
    
    print(f"  Found {len(model_files)} models with {sum(len(files) for files in model_files.values())} total files")
    for model, files in list(model_files.items())[:5]:  # Show first 5
        print(f"    {model}: {len(files)} files")
    if len(model_files) > 5:
        print(f"    ... and {len(model_files) - 5} more models")
    
    if not model_files:
        print(f"  No WUS-D3 {resolution} files found")
        return {}, {}
    
    amplitudes = {}
    pct_changes = {}
    
    # Process models one at a time to manage memory
    processed_count = 0
    max_models = 15  # Increased to get all WUS-D3 models
    
    for model_name, file_paths in model_files.items():
        if processed_count >= max_models:
            print(f"  Stopping after {max_models} models to manage memory")
            break
            
        print(f"  Processing WUS-D3 {resolution} model {processed_count + 1}/{min(len(model_files), max_models)}: {model_name}")
        
        # Process this model with coordinates
        amplitude, pct_change = process_wus_d3_model_with_coords(file_paths, model_name, lat_coords, lon_coords)
        
        if amplitude is not None and pct_change is not None:
            amplitudes[model_name] = amplitude
            pct_changes[model_name] = pct_change
            processed_count += 1
            print(f"    ✅ Success: {model_name} -> amplitude {amplitude.shape}, pct_change {pct_change:.2f}%")
        else:
            print(f"    ❌ Failed: {model_name}")
        
        # Force garbage collection
        import gc
        gc.collect()
    
    print(f"Successfully processed {len(amplitudes)} WUS-D3 {resolution} models")
    return amplitudes, pct_changes

def compute_correlations(amplitudes_dict, pct_changes_dict, dataset_name):
    """
    Compute correlation between regional mean percentage change and local seasonal amplitude.
    
    Args:
        amplitudes_dict: dict of model_name -> amplitude DataArray (spatial maps)
        pct_changes_dict: dict of model_name -> percentage change float (single values)
        dataset_name: string identifier for the dataset
    
    Returns:
        xarray DataArray with correlation coefficients (land-masked)
    """
    print(f"Computing correlations for {dataset_name}...")
    
    # Find common models
    common_models = list(set(amplitudes_dict.keys()) & set(pct_changes_dict.keys()))
    if not common_models:
        print(f"  No common models found for {dataset_name}")
        return None
    
    print(f"  Found {len(common_models)} common models: {common_models}")
    
    # Use first model's amplitude array as template for correlation map
    template_model = common_models[0]
    template_amp = amplitudes_dict[template_model]
    
    # Handle different dimension structures - ensure we get 2D template
    if template_amp.ndim > 2:
        # For arrays with extra dimensions, take first index to get 2D array
        extra_dims = [d for d in template_amp.dims if d not in ['lat2d', 'lon2d', 'lat', 'lon', 'latitude', 'longitude']]
        if extra_dims:
            template_amp_2d = template_amp.isel({extra_dims[0]: 0}) if len(extra_dims) == 1 else template_amp.isel({d: 0 for d in extra_dims})
        else:
            template_amp_2d = template_amp
    else:
        template_amp_2d = template_amp
    
    correlation_map = xr.zeros_like(template_amp_2d)
    
    # Get spatial dimensions from the 2D template
    spatial_dims = [dim for dim in template_amp_2d.dims if dim not in ['time', 'model', 'month']]
    
    if len(spatial_dims) != 2:
        print(f"  Expected 2 spatial dimensions, got {len(spatial_dims)}: {spatial_dims}")
        return None
    
    dim0, dim1 = spatial_dims
    
    print(f"  Computing correlations on {correlation_map.sizes[dim0]} x {correlation_map.sizes[dim1]} grid")
    
    # Collect percentage change values (same for all grid points)
    pct_values = [pct_changes_dict[model] for model in common_models]
    
    # Compute correlation at each grid point
    total_points = correlation_map.sizes[dim0] * correlation_map.sizes[dim1]
    processed = 0
    
    for i in range(correlation_map.sizes[dim0]):
        if i % max(1, correlation_map.sizes[dim0] // 10) == 0:
            print(f"    Progress: {i}/{correlation_map.sizes[dim0]} ({100*i/correlation_map.sizes[dim0]:.1f}%)")
        
        for j in range(correlation_map.sizes[dim1]):
            try:
                # Extract amplitude values at this grid point for all models
                amp_values = []
                
                for model in common_models:
                    amp_da = amplitudes_dict[model]
                    
                    # Handle different dimension structures (some have extra dims like 'model')
                    if amp_da.ndim > 2:
                        # For arrays with extra dimensions, take first index of extra dims
                        extra_dims = [d for d in amp_da.dims if d not in [dim0, dim1]]
                        if extra_dims:
                            amp_da_2d = amp_da.isel({extra_dims[0]: 0}) if len(extra_dims) == 1 else amp_da.isel({d: 0 for d in extra_dims})
                        else:
                            amp_da_2d = amp_da
                    else:
                        amp_da_2d = amp_da
                    
                    amp_val = amp_da_2d.isel({dim0: i, dim1: j}).values.item()
                    amp_values.append(amp_val)
                
                # Filter out NaN values
                valid_mask = ~np.isnan(amp_values)
                valid_amp = np.array(amp_values)[valid_mask]
                valid_pct = np.array(pct_values)[valid_mask]
                
                if len(valid_amp) >= 3:  # Need at least 3 points for correlation
                    corr_coef = np.corrcoef(valid_pct, valid_amp)[0, 1]
                    correlation_map.values[i, j] = corr_coef
                else:
                    correlation_map.values[i, j] = np.nan
                    
            except Exception as e:
                correlation_map.values[i, j] = np.nan
    
    # Create and apply land mask
    print(f"  Creating land mask for {dataset_name}...")
    
    # Get coordinate arrays for land masking
    lat_names = [name for name in ['lat', 'latitude', 'LAT', 'Latitude', 'lat2d', 'XLAT'] if name in correlation_map.coords]
    lon_names = [name for name in ['lon', 'longitude', 'LON', 'Longitude', 'lon2d', 'XLONG'] if name in correlation_map.coords]
    
    if lat_names and lon_names:
        lat_coord = correlation_map[lat_names[0]]
        lon_coord = correlation_map[lon_names[0]]
        
        # Create land mask
        land_mask = create_land_sea_mask(lat_coord.values, lon_coord.values)
        
        # Apply land mask - set ocean points to NaN
        correlation_map_masked = correlation_map.where(land_mask)
        
        print(f"  Applied land mask: {land_mask.sum()} / {land_mask.size} land points retained")
    else:
        print(f"  Warning: Could not find coordinates for land masking, using unmasked correlations")
        correlation_map_masked = correlation_map
    
    # Set attributes
    correlation_map_masked.name = 'regional_global_correlation_reversed'
    correlation_map_masked.attrs.update({
        'description': f'Correlation between SWNA regional mean percentage change and local seasonal amplitude ({dataset_name}) - Land masked',
        'region_bounds': f"Lat: {LAT_MIN}-{LAT_MAX}N, Lon: {LON_MIN}-{LON_MAX}W",
        'dataset': dataset_name,
        'computed_from_original_data': 'True',  # Convert boolean to string for NetCDF compatibility
        'num_models': len(common_models),
        'methodology': 'Regional pct change vs local seasonal amplitude',
        'land_masked': 'True'
    })
    
    print(f"  Correlation computation complete for {dataset_name}")
    return correlation_map_masked

def plot_single_map(ax, data_array, title, is_2d_coords, show_left_labels=True):
    """Plot a single correlation map on a given matplotlib axis."""
    if data_array is None:
        ax.text(0.5, 0.5, f"{title}\nData Unavailable", transform=ax.transAxes, 
                ha='center', va='center', fontsize=10, color='red')
        return None

    # Find coordinate names
    lat_cname = next((name for name in ['lat', 'latitude', 'LAT', 'Latitude', 'lat2d', 'XLAT'] if name in data_array.coords), None)
    lon_cname = next((name for name in ['lon', 'longitude', 'LON', 'Longitude', 'lon2d', 'XLONG'] if name in data_array.coords), None)
    
    if not lat_cname or not lon_cname:
        ax.text(0.5, 0.5, f"{title}\nNo Coordinates", transform=ax.transAxes, 
                ha='center', va='center', fontsize=10, color='red')
        return None
    
    plot_data = data_array
    
    # Handle longitude coordinate conversion - but skip cyclic point addition for irregular grids
    if not is_2d_coords and plot_data[lon_cname].ndim == 1:
        lon_vals = plot_data[lon_cname].values
        if np.min(lon_vals) >= 0 and np.max(lon_vals) <= 360:
            try:
                # Check if coordinates are equally spaced before adding cyclic point
                lon_diffs = np.diff(lon_vals)
                if np.allclose(lon_diffs, lon_diffs[0], rtol=1e-6):  # More lenient tolerance
                    # Coordinates are equally spaced, safe to add cyclic point
                    import cartopy.util as cutil
                    
                    # Add cyclic point to avoid white line at longitude boundaries
                    plot_data_with_cyclic, lon_cyclic = cutil.add_cyclic_point(
                        plot_data.values, coord=plot_data[lon_cname].values
                    )
                    
                    # Convert to -180:180 longitude system
                    lon_cyclic_180 = ((lon_cyclic + 180) % 360) - 180
                    
                    # Create new DataArray with cyclic data
                    new_coords = dict(plot_data.coords)
                    new_coords[lon_cname] = lon_cyclic_180
                    
                    plot_data = xr.DataArray(
                        plot_data_with_cyclic,
                        coords=new_coords,
                        dims=plot_data.dims,
                        attrs=plot_data.attrs
                    ).sortby(lon_cname)
                    
                    print(f"    Added cyclic point for {title}")
                else:
                    # Coordinates not equally spaced, just convert to -180:180
                    lon_standardized = ((plot_data[lon_cname] + 180) % 360) - 180
                    plot_data = plot_data.assign_coords({lon_cname: lon_standardized}).sortby(lon_cname)
                    print(f"    Converted coordinates for {title} (irregular spacing)")
                
            except (ImportError, ValueError) as e:
                # Fallback to simple longitude conversion
                lon_standardized = ((plot_data[lon_cname] + 180) % 360) - 180
                plot_data = plot_data.assign_coords({lon_cname: lon_standardized}).sortby(lon_cname)
                print(f"    Fallback coordinate conversion for {title}: {e}")
        else:
            # Already in -180:180 system, but ensure no gaps at boundaries
            lon_vals_sorted = np.sort(plot_data[lon_cname].values)
            if lon_vals_sorted[0] > -179 and lon_vals_sorted[-1] < 179:
                # Try adding cyclic point even for -180:180 data to avoid gaps
                try:
                    import cartopy.util as cutil
                    plot_data_with_cyclic, lon_cyclic = cutil.add_cyclic_point(
                        plot_data.values, coord=plot_data[lon_cname].values
                    )
                    
                    new_coords = dict(plot_data.coords)
                    new_coords[lon_cname] = lon_cyclic
                    
                    plot_data = xr.DataArray(
                        plot_data_with_cyclic,
                        coords=new_coords,
                        dims=plot_data.dims,
                        attrs=plot_data.attrs
                    ).sortby(lon_cname)
                    
                    print(f"    Added cyclic point to -180:180 data for {title}")
                except:
                    pass

    # Plot based on coordinate type
    if is_2d_coords:
        mesh = ax.pcolormesh(plot_data[lon_cname], plot_data[lat_cname], plot_data,
                             transform=ccrs.PlateCarree(), cmap=CORR_CMAP, 
                             vmin=CORR_VMIN, vmax=CORR_VMAX, shading='auto')
    else:
        mesh = plot_data.plot(ax=ax, x=lon_cname, y=lat_cname, transform=ccrs.PlateCarree(),
                              cmap=CORR_CMAP, vmin=CORR_VMIN, vmax=CORR_VMAX, 
                              add_colorbar=False)

    # Add geographic features
    ax.coastlines()
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    
    # Add region rectangle
    ax.add_patch(plt.Rectangle((LON_MIN, LAT_MIN), LON_MAX-LON_MIN, LAT_MAX-LAT_MIN, 
                               fill=False, edgecolor='orange', linewidth=2, 
                               transform=ccrs.PlateCarree(), zorder=10))
    
    # Set extent
    if "WUS-D3" in title:
        ax.set_extent([-125, -95, 25, 50], crs=ccrs.PlateCarree())
    else:
        ax.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())

    # Add gridlines
    gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                      linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.bottom_labels = True
    gl.left_labels = show_left_labels
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlines = False
    gl.ylines = False

    return mesh

def safe_is_2d_coords(data_array):
    """Determine if a DataArray has 2D spatial coordinates."""
    if data_array is None:
        return False
    
    lat_cname = None
    for name in ['lat', 'latitude', 'LAT', 'Latitude', 'lat2d', 'XLAT']:
        if name in data_array.coords:
            lat_cname = name
            break
    
    if lat_cname:
        return data_array[lat_cname].ndim > 1
    return False

def load_wus_d3_coordinates(resolution='d01'):
    """Load WUS-D3 coordinate arrays for the specified resolution."""
    try:
        lat_file = os.path.join(WUS_D3_COORDS_DIR, f'lat_values_{resolution}.npy')
        lon_file = os.path.join(WUS_D3_COORDS_DIR, f'lon_values_{resolution}.npy')
        
        if os.path.exists(lat_file) and os.path.exists(lon_file):
            lat_vals = np.load(lat_file)
            lon_vals = np.load(lon_file)
            return lat_vals, lon_vals
        else:
            print(f"    Warning: Coordinate files not found for {resolution}")
            return None, None
    except Exception as e:
        print(f"    Error loading coordinates for {resolution}: {e}")
        return None, None

def process_wus_d3_model_with_coords(file_paths, model_name, lat_coords, lon_coords):
    """
    Process WUS-D3 soil moisture time series for a single model with coordinate assignment.
    
    Returns:
        tuple: (seasonal_amplitude_map, regional_pct_change_value)
    """
    try:
        print(f"    Processing {len(file_paths)} files for {model_name}")
        
        # Separate files into historical and future based on filename/path
        hist_files = []
        future_files = []
        
        for filepath in file_paths:
            filepath_lower = filepath.lower()
            
            # WUS-D3 specific: check directory structure first
            if '/historical/' in filepath_lower:
                hist_files.append(filepath)
            elif '/future/' in filepath_lower:
                future_files.append(filepath)
        
        print(f"      Historical files: {len(hist_files)}, Future files: {len(future_files)}")
        
        if not hist_files or not future_files:
            print(f"    Missing historical or future files for {model_name}")
            return None, None
        
        # Process historical period
        print(f"    Processing historical period...")
        hist_data = None
        for filepath in hist_files:
            try:
                with xr.open_dataset(filepath, engine='h5netcdf') as ds:
                    sm_vars = [v for v in ds.data_vars if any(x in v.lower() for x in ['soil_m'])]
                    if not sm_vars:
                        continue
                    
                    sm_data = ds[sm_vars[0]]
                    
                    # Assign coordinates to the data
                    sm_data = sm_data.assign_coords({
                        'lat2d': (['lat2d', 'lon2d'], lat_coords),
                        'lon2d': (['lat2d', 'lon2d'], lon_coords)
                    })
                    
                    # Filter to historical period only
                    if 'time' in sm_data.dims:
                        try:
                            time_vals = sm_data.time.values
                            if hasattr(time_vals[0], 'year'):
                                years = [t.year for t in time_vals]
                            else:
                                years = [pd.Timestamp(t).year for t in time_vals]
                            
                            # Keep only historical years
                            hist_mask = [(y >= HIST_START and y <= HIST_END) for y in years]
                            if any(hist_mask):
                                sm_hist = sm_data.isel(time=hist_mask).load()
                                if hist_data is None:
                                    hist_data = sm_hist
                                else:
                                    hist_data = xr.concat([hist_data, sm_hist], dim='time')
                        except Exception as e:
                            print(f"        Error processing {os.path.basename(filepath)}: {e}")
                            continue
            except Exception as e:
                print(f"        Error opening {os.path.basename(filepath)}: {e}")
                continue
        
        # Process future period
        print(f"    Processing future period...")
        future_data = None
        for filepath in future_files:
            try:
                with xr.open_dataset(filepath, engine='h5netcdf') as ds:
                    sm_vars = [v for v in ds.data_vars if any(x in v.lower() for x in ['soil_m'])]
                    if not sm_vars:
                        continue
                    
                    sm_data = ds[sm_vars[0]]
                    
                    # Assign coordinates to the data
                    sm_data = sm_data.assign_coords({
                        'lat2d': (['lat2d', 'lon2d'], lat_coords),
                        'lon2d': (['lat2d', 'lon2d'], lon_coords)
                    })
                    
                    # Filter to future period only
                    if 'time' in sm_data.dims:
                        try:
                            time_vals = sm_data.time.values
                            if hasattr(time_vals[0], 'year'):
                                years = [t.year for t in time_vals]
                            else:
                                years = [pd.Timestamp(t).year for t in time_vals]
                            
                            # Keep only future years
                            future_mask = [(y >= FUTURE_START and y <= FUTURE_END) for y in years]
                            if any(future_mask):
                                sm_future = sm_data.isel(time=future_mask).load()
                                if future_data is None:
                                    future_data = sm_future
                                else:
                                    future_data = xr.concat([future_data, sm_future], dim='time')
                        except Exception as e:
                            print(f"        Error processing {os.path.basename(filepath)}: {e}")
                            continue
            except Exception as e:
                print(f"        Error opening {os.path.basename(filepath)}: {e}")
                continue
        
        if hist_data is None or future_data is None:
            print(f"    No valid data extracted for {model_name}")
            return None, None
        
        if len(hist_data.time) == 0 or len(future_data.time) == 0:
            print(f"    Insufficient time data for {model_name} (hist: {len(hist_data.time)}, future: {len(future_data.time)})")
            return None, None
        
        print(f"    Computing seasonal amplitude...")
        # 1. Compute seasonal amplitude at each grid point (from historical period)
        seasonal_amplitude = compute_seasonal_amplitude_gridpoint(hist_data)
        
        print(f"    Computing regional percentage change...")
        # 2. Compute regional percentage change (single value)
        regional_pct_change = compute_regional_percentage_change(
            hist_data, future_data, (LAT_MIN, LAT_MAX), (LON_MIN_0_360, LON_MAX_0_360)
        )
        
        print(f"    Processed {model_name}: amplitude shape {seasonal_amplitude.shape}, pct change {regional_pct_change:.2f}%")
        
        # Clean up
        del hist_data, future_data
        
        return seasonal_amplitude, regional_pct_change
        
    except Exception as e:
        print(f"    Error processing {model_name}: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def regrid_to_common_grid(data_dict, target_resolution=2.5):
    """
    Regrid all CMIP6 models to a common latitude-longitude grid.
    
    Args:
        data_dict: dict of model_name -> xarray DataArray
        target_resolution: target grid resolution in degrees
    
    Returns:
        dict of model_name -> regridded xarray DataArray
    """
    print(f"  Regridding {len(data_dict)} models to common {target_resolution}° grid...")
    
    # Create target grid
    target_lat = np.arange(-90, 90 + target_resolution, target_resolution)
    target_lon = np.arange(0, 360, target_resolution)
    
    regridded_dict = {}
    
    for model_name, data_array in data_dict.items():
        try:
            # Find coordinate names
            lat_names = [name for name in ['lat', 'latitude', 'LAT', 'Latitude'] if name in data_array.coords]
            lon_names = [name for name in ['lon', 'longitude', 'LON', 'Longitude'] if name in data_array.coords]
            
            if not lat_names or not lon_names:
                print(f"    Warning: No standard lat/lon coordinates found for {model_name}")
                continue
                
            lat_name = lat_names[0]
            lon_name = lon_names[0]
            
            # Get original coordinates
            orig_lat = data_array[lat_name].values
            orig_lon = data_array[lon_name].values
            
            # Convert longitude to 0-360 if needed
            if np.min(orig_lon) < 0:
                # Convert from -180:180 to 0:360
                orig_lon = (orig_lon + 360) % 360
                data_array = data_array.assign_coords({lon_name: orig_lon})
                # Sort by longitude
                data_array = data_array.sortby(lon_name)
            
            # Simple interpolation to target grid
            regridded = data_array.interp({
                lat_name: target_lat,
                lon_name: target_lon
            }, method='linear')
            
            # Rename coordinates to standard names
            if lat_name != 'lat':
                regridded = regridded.rename({lat_name: 'lat'})
            if lon_name != 'lon':
                regridded = regridded.rename({lon_name: 'lon'})
            
            regridded_dict[model_name] = regridded
            print(f"    Regridded {model_name}: {data_array.shape} -> {regridded.shape}")
            
        except Exception as e:
            print(f"    Error regridding {model_name}: {e}")
            continue
    
    print(f"  Successfully regridded {len(regridded_dict)}/{len(data_dict)} models")
    return regridded_dict

def create_land_sea_mask(lat_coords, lon_coords):
    """
    Create a land-sea mask for the given coordinates.
    Uses cartopy's Natural Earth land feature to determine land areas.
    
    Args:
        lat_coords: latitude coordinate array
        lon_coords: longitude coordinate array
    
    Returns:
        2D boolean array where True = land, False = ocean
    """
    try:
        import cartopy.io.shapereader as shpreader
        from shapely.geometry import Point
        from shapely.ops import unary_union
        
        # Get land geometries from Natural Earth
        land_shp_fname = shpreader.natural_earth(resolution='50m', category='physical', name='land')
        land_geom = [record.geometry for record in shpreader.Reader(land_shp_fname).records()]
        
        # Create a union of all land geometries
        land_union = unary_union(land_geom)
        
        # Create coordinate meshgrid
        if lon_coords.ndim == 1 and lat_coords.ndim == 1:
            lon_mesh, lat_mesh = np.meshgrid(lon_coords, lat_coords)
        else:
            lon_mesh, lat_mesh = lon_coords, lat_coords
        
        # Convert longitudes to -180:180 for shapely
        lon_mesh_180 = ((lon_mesh + 180) % 360) - 180
        
        # Create mask
        mask = np.zeros(lon_mesh.shape, dtype=bool)
        
        print(f"    Creating land mask for {mask.shape} grid...")
        
        for i in range(mask.shape[0]):
            if i % max(1, mask.shape[0] // 10) == 0:
                print(f"      Progress: {i}/{mask.shape[0]} ({100*i/mask.shape[0]:.0f}%)")
            
            for j in range(mask.shape[1]):
                try:
                    point = Point(lon_mesh_180[i, j], lat_mesh[i, j])
                    mask[i, j] = land_union.contains(point) or land_union.intersects(point)
                except:
                    mask[i, j] = False
        
        print(f"      Land points: {mask.sum()} / {mask.size} ({100*mask.sum()/mask.size:.1f}%)")
        return mask
        
    except ImportError:
        print("    Warning: Shapely not available, using simple land mask based on coordinates")
        # Fallback: simple heuristic land mask
        if lon_coords.ndim == 1 and lat_coords.ndim == 1:
            lon_mesh, lat_mesh = np.meshgrid(lon_coords, lat_coords)
        else:
            lon_mesh, lat_mesh = lon_coords, lat_coords
        
        # Very basic land mask - exclude obvious ocean areas
        mask = np.ones(lon_mesh.shape, dtype=bool)
        
        # Exclude some major ocean areas (very rough approximation)
        lon_180 = ((lon_mesh + 180) % 360) - 180
        
        # Pacific Ocean (rough)
        pacific_mask = (lon_180 >= -180) & (lon_180 <= -90) & (lat_mesh >= -60) & (lat_mesh <= 60)
        pacific_mask |= (lon_180 >= 120) & (lon_180 <= 180) & (lat_mesh >= -60) & (lat_mesh <= 60)
        
        # Atlantic Ocean (rough)
        atlantic_mask = (lon_180 >= -60) & (lon_180 <= 20) & (lat_mesh >= -60) & (lat_mesh <= 70)
        atlantic_mask &= ~((lon_180 >= -20) & (lon_180 <= 60) & (lat_mesh >= -40) & (lat_mesh <= 40))  # Exclude Africa/Europe
        
        # Indian Ocean (rough)  
        indian_mask = (lon_180 >= 40) & (lon_180 <= 120) & (lat_mesh >= -60) & (lat_mesh <= 30)
        indian_mask &= ~((lon_180 >= 60) & (lon_180 <= 150) & (lat_mesh >= 0) & (lat_mesh <= 50))  # Exclude Asia
        
        mask &= ~(pacific_mask | atlantic_mask | indian_mask)
        
        print(f"    Simple land mask created: {mask.sum()} / {mask.size} land points")
        return mask
        
    except Exception as e:
        print(f"    Error creating land mask: {e}")
        # Return all-land mask as fallback
        if lon_coords.ndim == 1 and lat_coords.ndim == 1:
            return np.ones((len(lat_coords), len(lon_coords)), dtype=bool)
        else:
            return np.ones(lon_coords.shape, dtype=bool)

def main():
    """Main function to generate Figure S1 from original data."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CORR_DATA_DIR, exist_ok=True)
    
    print("=" * 70)
    print("Generating Figure S1 from Original Model Data")
    print("Methodology: Regional % change vs Local seasonal amplitude")
    print("=" * 70)
    
    correlations = {}
    
    try:
        # Process CMIP6 data
        print("\n1. Processing CMIP6 data...")
        cmip6_amp, cmip6_pct = process_cmip6_data()
        if cmip6_amp and cmip6_pct:
            # Regrid CMIP6 amplitudes to common grid before correlation
            print("  Regridding CMIP6 seasonal amplitudes to common grid...")
            cmip6_amp_regridded = regrid_to_common_grid(cmip6_amp, target_resolution=2.5)
            if cmip6_amp_regridded:
                correlations['CMIP6'] = compute_correlations(cmip6_amp_regridded, cmip6_pct, 'CMIP6')
            else:
                print("  Warning: CMIP6 regridding failed, skipping correlations")
        
        # Process WUS-D3 D01 (45km) data
        print("\n2. Processing WUS-D3 D01 (45km) data...")
        wus_d01_amp, wus_d01_pct = process_wus_d3_data('d01')
        if wus_d01_amp and wus_d01_pct:
            correlations['WUS-D3 (45km)'] = compute_correlations(wus_d01_amp, wus_d01_pct, 'WUS-D3 D01')
        
        # Process WUS-D3 D02 (9km) data - skip for now (not used in figure)
        # print("\n3. Processing WUS-D3 D02 (9km) data...")
        # wus_d02_amp, wus_d02_pct = process_wus_d3_data('d02')
        # if wus_d02_amp and wus_d02_pct:
        #     correlations['WUS-D3 (9km)'] = compute_correlations(wus_d02_amp, wus_d02_pct, 'WUS-D3 D02')
        
        # Create figure - two panels: top (CMIP6) and bottom centered (WUS-D3 D01)
        print("\n4. Creating Figure S1...")
        fig = plt.figure(figsize=(12, 8))
        
        # Panel layout
        panel_height = 0.42
        vertical_gap = 0.08
        
        # Top panel (CMIP6) - full width
        top_panel_left = 0.05
        top_panel_width = 0.86  # leaves room on right for colorbar
        ax_cmip6 = fig.add_axes([top_panel_left, 0.5 + vertical_gap/2, top_panel_width, panel_height],
                                 projection=ccrs.PlateCarree())
        
        # Bottom panel (WUS-D3 D01) - centered, same width as top panel
        bottom_panel_width = top_panel_width  # Same width as top panel
        bottom_panel_left = top_panel_left  # Same left position (centered)
        ax_wus_d01 = fig.add_axes([bottom_panel_left, 0.05, bottom_panel_width, panel_height],
                                   projection=ccrs.PlateCarree())
        
        # Colorbar positioned just to the right of panels
        cbar_ax = fig.add_axes([top_panel_left + top_panel_width + 0.02, 0.05, 0.02, 0.84])  # x = 0.93

        # Plot panels
        mesh_cmip6 = plot_single_map(ax_cmip6, correlations.get('CMIP6'), "CMIP6", 
                                     is_2d_coords=safe_is_2d_coords(correlations.get('CMIP6')), show_left_labels=True)
        
        mesh_d01 = plot_single_map(ax_wus_d01, correlations.get('WUS-D3 (45km)'), "WUS-D3 D01 (45km)", 
                                   is_2d_coords=safe_is_2d_coords(correlations.get('WUS-D3 (45km)')), show_left_labels=True)
        
        # Add panel labels
        for ax, label in [(ax_cmip6, '(a)'), (ax_wus_d01, '(b)')]:
            ax.text(0.02, 0.95, label, transform=ax.transAxes,
                   fontsize=14, fontweight='bold', va='top', 
                   bbox=dict(facecolor='white', alpha=1.0, edgecolor='none', pad=2))
        
        # Add colorbar
        mappable = mesh_cmip6 or mesh_d01
        if mappable:
            fig.colorbar(mappable, cax=cbar_ax, label='Pearson Correlation')
        
        # Save figure
        output_path = os.path.join(OUTPUT_DIR, 'figure_s1.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
        print(f"\nSaved: {output_path}")
        
        # Save correlation data
        for dataset_name, corr_data in correlations.items():
            if corr_data is not None:
                safe_name = dataset_name.replace(' ', '_').replace('(', '').replace(')', '').lower()
                corr_file = os.path.join(CORR_DATA_DIR, f'correlation_from_original_{safe_name}.nc')
                corr_data.to_netcdf(corr_file)
                print(f"Saved correlation data: {corr_file}")
        
        plt.close(fig)
        
        # Print summary
        print("\n" + "=" * 70)
        print("Summary:")
        for dataset_name, corr_data in correlations.items():
            if corr_data is not None:
                n_models = corr_data.attrs.get('num_models', 'unknown')
                print(f"  {dataset_name}: {n_models} models processed")
            else:
                print(f"  {dataset_name}: No data processed")
        print("Figure S1 generation complete!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nError in main execution: {e}")
        traceback.print_exc()

if __name__ == '__main__':
    main() 