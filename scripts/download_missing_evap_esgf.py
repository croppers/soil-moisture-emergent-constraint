#!/usr/bin/env python3
"""
Search ESGF for evaporation data for the 3 missing models:
- CANESM5-1
- KACE-1-0-G
- UKESM1-0-LL

Then provide download instructions or attempt download.
"""

import requests
import json
import time
from pathlib import Path

# Missing models
MISSING_MODELS = [
    'CanESM5-1',
    'KACE-1-0-G',
    'UKESM1-0-LL'
]

ESGF_BASE_URL = 'https://esgf-node.llnl.gov/esg-search/search'

def search_esgf(model_name, experiment='historical', variable='evspsbl', timeout=30):
    """Search ESGF for evaporation data."""
    params = {
        'project': 'CMIP6',
        'experiment_id': experiment,
        'variable_id': variable,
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

def extract_download_info(docs):
    """Extract download URLs and metadata from ESGF search results."""
    download_info = []
    
    for doc in docs:
        info = {
            'title': doc.get('title', 'Unknown'),
            'dataset_id': doc.get('id', 'Unknown'),
            'variant_label': doc.get('variant_label', doc.get('member_id', 'Unknown')),
            'time_range': doc.get('time_range', 'Unknown'),
            'size': doc.get('size', 'Unknown'),
        }
        
        # Extract download URLs
        urls = []
        if 'url' in doc:
            url_list = doc['url'] if isinstance(doc['url'], list) else [doc['url']]
            for url in url_list:
                if 'HTTPServer' in url or 'OPENDAP' in url:
                    urls.append(url)
        info['download_urls'] = urls
        
        # Extract file information
        if 'files' in doc:
            files = doc['files'] if isinstance(doc['files'], list) else [doc['files']]
            file_info = []
            for f in files:
                if isinstance(f, dict):
                    file_info.append({
                        'name': f.get('name', 'Unknown'),
                        'size': f.get('size', 'Unknown'),
                        'checksum': f.get('checksum', 'Unknown'),
                        'checksum_type': f.get('checksum_type', 'Unknown'),
                    })
            info['files'] = file_info
        
        download_info.append(info)
    
    return download_info

def main():
    print("=" * 80)
    print("Searching ESGF for Missing Evaporation Data")
    print("=" * 80)
    print(f"\nModels to check: {', '.join(MISSING_MODELS)}")
    print(f"Variable: evspsbl (evaporation)")
    print(f"ESGF Search URL: {ESGF_BASE_URL}\n")
    
    results = []
    
    for i, model_name in enumerate(MISSING_MODELS, 1):
        print(f"[{i}/{len(MISSING_MODELS)}] Checking {model_name}...")
        
        # Check historical
        print("  Searching historical...")
        hist_docs = search_esgf(model_name, 'historical')
        
        if hist_docs is None:
            print("    ✗ Search failed")
            hist_info = None
        elif len(hist_docs) == 0:
            print("    ✗ No data found")
            hist_info = None
        else:
            hist_info = extract_download_info(hist_docs)
            variants = set()
            for doc in hist_docs:
                if 'variant_label' in doc:
                    val = doc['variant_label']
                    if isinstance(val, list):
                        variants.update(val)
                    else:
                        variants.add(val)
                elif 'member_id' in doc:
                    val = doc['member_id']
                    if isinstance(val, list):
                        variants.update(val)
                    else:
                        variants.add(val)
            variants = sorted(list(variants))
            print(f"    ✓ Found {len(hist_docs)} datasets, {len(variants)} variant(s): {variants[:3]}{'...' if len(variants) > 3 else ''}")
            if hist_info:
                print(f"      First dataset: {hist_info[0]['title'][:80]}...")
        
        time.sleep(0.5)  # Be nice to the server
        
        # Check ssp370
        print("  Searching ssp370...")
        ssp370_docs = search_esgf(model_name, 'ssp370')
        
        if ssp370_docs is None:
            print("    ✗ Search failed")
            ssp370_info = None
        elif len(ssp370_docs) == 0:
            print("    ✗ No data found")
            ssp370_info = None
        else:
            ssp370_info = extract_download_info(ssp370_docs)
            variants = set()
            for doc in ssp370_docs:
                if 'variant_label' in doc:
                    val = doc['variant_label']
                    if isinstance(val, list):
                        variants.update(val)
                    else:
                        variants.add(val)
                elif 'member_id' in doc:
                    val = doc['member_id']
                    if isinstance(val, list):
                        variants.update(val)
                    else:
                        variants.add(val)
            variants = sorted(list(variants))
            print(f"    ✓ Found {len(ssp370_docs)} datasets, {len(variants)} variant(s): {variants[:3]}{'...' if len(variants) > 3 else ''}")
            if ssp370_info:
                print(f"      First dataset: {ssp370_info[0]['title'][:80]}...")
        
        # Check if both are available
        has_both = (hist_docs is not None and len(hist_docs) > 0) and (ssp370_docs is not None and len(ssp370_docs) > 0)
        status = "✓ Available" if has_both else "✗ Missing"
        
        results.append({
            'model': model_name,
            'historical_available': hist_docs is not None and len(hist_docs) > 0,
            'historical_count': len(hist_docs) if hist_docs else 0,
            'historical_info': hist_info,
            'ssp370_available': ssp370_docs is not None and len(ssp370_docs) > 0,
            'ssp370_count': len(ssp370_docs) if ssp370_docs else 0,
            'ssp370_info': ssp370_info,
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
    
    print(f"\nModels with NO evaporation data: {len(not_available)}")
    for r in not_available:
        print(f"  ✗ {r['model']}")
    
    # Detailed download information
    print("\n" + "=" * 80)
    print("DETAILED DOWNLOAD INFORMATION")
    print("=" * 80)
    
    for r in results:
        if r['has_both'] or r['historical_available'] or r['ssp370_available']:
            print(f"\n{r['model']}:")
            
            if r['historical_available'] and r['historical_info']:
                print(f"\n  Historical ({r['historical_count']} datasets):")
                for i, info in enumerate(r['historical_info'][:3], 1):  # Show first 3
                    print(f"    Dataset {i}:")
                    print(f"      Title: {info['title'][:100]}")
                    print(f"      Variant: {info['variant_label']}")
                    print(f"      Time range: {info['time_range']}")
                    if info['download_urls']:
                        print(f"      Download URLs: {len(info['download_urls'])} found")
                        for url in info['download_urls'][:2]:  # Show first 2
                            print(f"        - {url[:80]}...")
                    if info.get('files'):
                        print(f"      Files: {len(info['files'])} file(s)")
                        for f in info['files'][:2]:  # Show first 2
                            print(f"        - {f['name']} ({f['size']} bytes)")
            
            if r['ssp370_available'] and r['ssp370_info']:
                print(f"\n  SSP370 ({r['ssp370_count']} datasets):")
                for i, info in enumerate(r['ssp370_info'][:3], 1):  # Show first 3
                    print(f"    Dataset {i}:")
                    print(f"      Title: {info['title'][:100]}")
                    print(f"      Variant: {info['variant_label']}")
                    print(f"      Time range: {info['time_range']}")
                    if info['download_urls']:
                        print(f"      Download URLs: {len(info['download_urls'])} found")
                        for url in info['download_urls'][:2]:  # Show first 2
                            print(f"        - {url[:80]}...")
                    if info.get('files'):
                        print(f"      Files: {len(info['files'])} file(s)")
                        for f in info['files'][:2]:  # Show first 2
                            print(f"        - {f['name']} ({f['size']} bytes)")
    
    # Download instructions
    print("\n" + "=" * 80)
    print("DOWNLOAD INSTRUCTIONS")
    print("=" * 80)
    print("\nTo download these files, you have several options:")
    print("\n1. Using ESGF Web Interface:")
    print("   - Go to: https://esgf-node.llnl.gov/search/cmip6/")
    print("   - Search for: variable_id=evspsbl, source_id=<model_name>")
    print("   - Select datasets and download via web interface")
    print("\n2. Using ESGF Data Node:")
    print("   - Use the HTTPServer URLs shown above")
    print("   - Note: Some nodes may require registration")
    print("\n3. Using wget (if you have ESGF credentials):")
    print("   - First, get your ESGF credentials from: https://esgf-node.llnl.gov/")
    print("   - Then use wget with authentication")
    print("\n4. Using Python with requests (requires authentication):")
    print("   - You'll need to set up ESGF authentication")
    print("   - See: https://esgf.github.io/esgf-user-support/user-guide/")
    
    # Check if we can provide direct download links
    print("\n" + "=" * 80)
    print("DIRECT DOWNLOAD LINKS (if available)")
    print("=" * 80)
    
    for r in results:
        if r['has_both']:
            print(f"\n{r['model']}:")
            if r['historical_info'] and r['historical_info'][0].get('download_urls'):
                print(f"  Historical: {r['historical_info'][0]['download_urls'][0]}")
            if r['ssp370_info'] and r['ssp370_info'][0].get('download_urls'):
                print(f"  SSP370: {r['ssp370_info'][0]['download_urls'][0]}")

if __name__ == '__main__':
    main()








