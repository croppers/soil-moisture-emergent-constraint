#!/usr/bin/env python3
"""
Check ESGF for precipitation data availability
for the 11 CMIP6 models that have SM but no PR files.
Uses ESGF search API directly.
"""

import requests
import json
import time

# Models with SM but no PR files
MISSING_MODELS = [
    'ACCESS-CM2',
    'BCC-CSM2-MR',
    'CESM2',
    'CMCC-CM2-SR5',
    'CMCC-ESM2',
    'CNRM-CM6-1',
    'CNRM-ESM2-1',
    'CanESM5',
    'CanESM5-1',
    'EC-Earth3',
    'EC-Earth3-Veg'
]

ESGF_BASE_URL = 'https://esgf-node.llnl.gov/esg-search/search'

def search_esgf(model_name, experiment='historical', timeout=30):
    """Search ESGF for precipitation data."""
    # Use simpler query format
    params = {
        'project': 'CMIP6',
        'experiment_id': experiment,
        'variable_id': 'pr',
        'frequency': 'mon',
        'table_id': 'Amon',
        'source_id': model_name,
        'format': 'application/solr+json',
        'limit': 100
    }
    
    try:
        response = requests.get(ESGF_BASE_URL, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        
        if 'response' in data and 'docs' in data['response']:
            docs = data['response']['docs']
            return docs
        return []
        
    except Exception as e:
        print(f"    Error searching: {e}")
        return None

def main():
    print("=" * 80)
    print("Checking ESGF for Precipitation Data Availability")
    print("=" * 80)
    print(f"\nChecking {len(MISSING_MODELS)} models...")
    print(f"ESGF Search URL: {ESGF_BASE_URL}\n")
    
    results = []
    
    for i, model_name in enumerate(MISSING_MODELS, 1):
        print(f"[{i}/{len(MISSING_MODELS)}] Checking {model_name}...")
        
        # Check historical
        print("  Searching historical...")
        hist_docs = search_esgf(model_name, 'historical')
        
        if hist_docs is None:
            print("    ✗ Search failed")
            hist_count, hist_variants, hist_times = 0, [], []
        elif len(hist_docs) == 0:
            print("    ✗ No data found")
            hist_count, hist_variants, hist_times = 0, [], []
        else:
            hist_count = len(hist_docs)
            # Extract variants
            hist_variants = set()
            hist_times = set()
            for doc in hist_docs:
                if 'member_id' in doc:
                    val = doc['member_id']
                    if isinstance(val, list):
                        hist_variants.update(val)
                    else:
                        hist_variants.add(val)
                if 'variant_label' in doc:
                    val = doc['variant_label']
                    if isinstance(val, list):
                        hist_variants.update(val)
                    else:
                        hist_variants.add(val)
                if 'time_range' in doc:
                    val = doc['time_range']
                    if isinstance(val, list):
                        hist_times.update([str(v) for v in val])
                    else:
                        hist_times.add(str(val))
            
            hist_variants = sorted(list(hist_variants))
            hist_times = sorted(list(hist_times))
            print(f"    ✓ Found {hist_count} datasets, {len(hist_variants)} variant(s): {hist_variants[:3]}{'...' if len(hist_variants) > 3 else ''}")
        
        time.sleep(0.5)  # Be nice to the server
        
        # Check ssp370
        print("  Searching ssp370...")
        ssp370_docs = search_esgf(model_name, 'ssp370')
        
        if ssp370_docs is None:
            print("    ✗ Search failed")
            ssp370_count, ssp370_variants, ssp370_times = 0, [], []
        elif len(ssp370_docs) == 0:
            print("    ✗ No data found")
            ssp370_count, ssp370_variants, ssp370_times = 0, [], []
        else:
            ssp370_count = len(ssp370_docs)
            # Extract variants
            ssp370_variants = set()
            ssp370_times = set()
            for doc in ssp370_docs:
                if 'member_id' in doc:
                    val = doc['member_id']
                    if isinstance(val, list):
                        ssp370_variants.update(val)
                    else:
                        ssp370_variants.add(val)
                if 'variant_label' in doc:
                    val = doc['variant_label']
                    if isinstance(val, list):
                        ssp370_variants.update(val)
                    else:
                        ssp370_variants.add(val)
                if 'time_range' in doc:
                    val = doc['time_range']
                    if isinstance(val, list):
                        ssp370_times.update([str(v) for v in val])
                    else:
                        ssp370_times.add(str(val))
            
            ssp370_variants = sorted(list(ssp370_variants))
            ssp370_times = sorted(list(ssp370_times))
            print(f"    ✓ Found {ssp370_count} datasets, {len(ssp370_variants)} variant(s): {ssp370_variants[:3]}{'...' if len(ssp370_variants) > 3 else ''}")
        
        # Check if both are available
        has_both = (hist_count > 0) and (ssp370_count > 0)
        status = "✓ Available" if has_both else "✗ Missing"
        
        results.append({
            'model': model_name,
            'historical_available': hist_count > 0,
            'historical_count': hist_count,
            'historical_variants': len(hist_variants),
            'ssp370_available': ssp370_count > 0,
            'ssp370_count': ssp370_count,
            'ssp370_variants': len(ssp370_variants),
            'has_both': has_both,
            'status': status
        })
        
        print(f"  Status: {status}\n")
        time.sleep(0.5)  # Be nice to the server
    
    # Summary
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    available_both = [r for r in results if r['has_both']]
    available_hist_only = [r for r in results if r['historical_available'] and not r['ssp370_available']]
    available_ssp370_only = [r for r in results if r['ssp370_available'] and not r['historical_available']]
    not_available = [r for r in results if not r['historical_available'] and not r['ssp370_available']]
    
    print(f"\nModels with BOTH historical and ssp370: {len(available_both)}")
    for r in available_both:
        print(f"  ✓ {r['model']} (hist: {r['historical_count']} datasets, ssp370: {r['ssp370_count']} datasets)")
    
    print(f"\nModels with historical ONLY: {len(available_hist_only)}")
    for r in available_hist_only:
        print(f"  ⚠ {r['model']} (missing ssp370)")
    
    print(f"\nModels with ssp370 ONLY: {len(available_ssp370_only)}")
    for r in available_ssp370_only:
        print(f"  ⚠ {r['model']} (missing historical)")
    
    print(f"\nModels with NO precipitation data: {len(not_available)}")
    for r in not_available:
        print(f"  ✗ {r['model']}")
    
    print(f"\n\nTotal models that could be added: {len(available_both)}")
    
    # Detailed table
    print("\n" + "=" * 80)
    print("DETAILED RESULTS")
    print("=" * 80)
    for r in results:
        print(f"\n{r['model']}:")
        print(f"  Historical: {'✓' if r['historical_available'] else '✗'} ({r['historical_count']} datasets, {r['historical_variants']} variants)")
        print(f"  SSP370:     {'✓' if r['ssp370_available'] else '✗'} ({r['ssp370_count']} datasets, {r['ssp370_variants']} variants)")
        print(f"  Status: {r['status']}")

if __name__ == '__main__':
    main()

