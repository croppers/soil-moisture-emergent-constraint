#!/usr/bin/env python3
"""
Debug CMIP6 download to see what's happening
"""

import requests
import json

def debug_model_detailed(model_name):
    base_url = 'https://esgf-node.llnl.gov/esg-search/search'
    
    # Try with more comprehensive fields
    params = {
        'project': 'CMIP6',
        'experiment_id': 'ssp370',
        'variable_id': 'pr',
        'frequency': 'mon',
        'source_id': model_name,
        'format': 'application/solr+json',
        'limit': 3,
        'fields': '*'  # Get all available fields
    }
    
    print(f"=== Debugging {model_name} (all fields) ===")
    
    try:
        response = requests.get(base_url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        files = data['response']['docs']
        print(f"Found {len(files)} files")
        
        if files:
            file = files[0]  # Just look at first file
            print(f"\nAll fields for first file:")
            for key, value in file.items():
                if 'url' in key.lower() or 'link' in key.lower():
                    print(f"  {key}: {value}")
            
            # Also show some key fields
            print(f"\nKey fields:")
            print(f"  id: {file.get('id', 'N/A')}")
            print(f"  title: {file.get('title', 'N/A')}")
            print(f"  master_id: {file.get('master_id', 'N/A')}")
            print(f"  url: {file.get('url', 'N/A')}")
                        
    except Exception as e:
        print(f"Error: {e}")

def try_esgf_search_api(model_name):
    """Try the ESGF search API with wget script generation"""
    base_url = 'https://esgf-node.llnl.gov/esg-search/wget'
    
    params = {
        'project': 'CMIP6',
        'experiment_id': 'ssp370',
        'variable_id': 'pr',
        'frequency': 'mon',
        'source_id': model_name,
        'variant_label': 'r1i1p1f1',  # Try specific variant
        'limit': 5
    }
    
    print(f"\n=== Trying wget script approach for {model_name} ===")
    
    try:
        response = requests.get(base_url, params=params, timeout=15)
        response.raise_for_status()
        
        # This should return a wget script
        script_content = response.text
        print(f"Wget script length: {len(script_content)} characters")
        
        # Look for actual download URLs in the script
        lines = script_content.split('\n')
        url_lines = [line for line in lines if 'http' in line and '.nc' in line]
        
        print(f"Found {len(url_lines)} download URLs")
        for i, url_line in enumerate(url_lines[:3]):
            # Extract just the URL part
            url = url_line.strip().split()[-1] if url_line.strip().split() else url_line
            if url.startswith('http'):
                print(f"  URL {i+1}: {url}")
        
        return url_lines
        
    except Exception as e:
        print(f"Error with wget approach: {e}")
        return []

# Test both approaches
debug_model_detailed('ACCESS-CM2')
wget_urls = try_esgf_search_api('ACCESS-CM2') 