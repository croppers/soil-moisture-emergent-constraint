#!/usr/bin/env python3
"""
Alternative approach for CMIP6 data download using public repositories
"""

import os
import subprocess
import requests
from pathlib import Path

# Try alternative data sources
def check_alternative_sources():
    """Check alternative sources for CMIP6 data"""
    
    print("=== Checking Alternative CMIP6 Data Sources ===")
    
    # Option 1: Check if we can use a simpler ESGF approach
    print("\n1. Checking ESGF node direct access...")
    
    # Try a direct HTTP access approach
    test_url = "https://esgf-data1.llnl.gov/thredds/catalog/css03_data/CMIP6/ScenarioMIP/CSIRO-ARCCSS/ACCESS-CM2/ssp370/r1i1p1f1/Amon/pr/gn/v20191108/catalog.html"
    
    try:
        response = requests.get(test_url, timeout=10)
        if response.status_code == 200:
            print("  ✓ ESGF THREDDS catalog accessible")
            return "thredds"
        else:
            print(f"  ✗ ESGF THREDDS not accessible (status: {response.status_code})")
    except Exception as e:
        print(f"  ✗ ESGF THREDDS error: {e}")
    
    # Option 2: Check Pangeo Cloud
    print("\n2. Checking Pangeo CMIP6 cloud access...")
    try:
        # This would require intake-esm and cloud access
        print("  Note: This would require setting up intake-esm and cloud credentials")
        print("  Pangeo has CMIP6 data in cloud format (zarr)")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    
    # Option 3: Suggest manual download
    print("\n3. Manual download approach:")
    print("  You can manually download CMIP6 data from:")
    print("  - ESGF nodes (requires registration): https://esgf-node.llnl.gov/search/cmip6/")
    print("  - Earth System Grid: https://esgf.llnl.gov/")
    print("  - DKRZ: https://esgf-data.dkrz.de/search/cmip6/")
    
    return None

def create_download_guide():
    """Create a guide for manual CMIP6 download"""
    
    guide_content = """# CMIP6 SSP3-7.0 Precipitation Download Guide

## Required Data Specifications:
- Project: CMIP6
- Experiment: ssp370 
- Variable: pr (precipitation)
- Frequency: monthly (Amon)
- Time period: 2015-2100

## Models to Download:
ACCESS-CM2, BCC-CSM2-MR, CESM2, CMCC-CM2-SR5, CMCC-ESM2, CNRM-CM6-1, 
CNRM-ESM2-1, CanESM5, CanESM5-1, EC-Earth3, EC-Earth3-Veg, FGOALS-g3, 
GFDL-ESM4, GISS-E2-1-G, IPSL-CM6A-LR, KACE-1-0-G, MIROC6, MPI-ESM1-2-HR, 
MPI-ESM1-2-LR, MRI-ESM2-0, NorESM2-LM, NorESM2-MM, TaiESM1, UKESM1-0-LL

## Download Options:

### Option 1: ESGF Node (Recommended)
1. Register at: https://esgf-node.llnl.gov/
2. Go to search: https://esgf-node.llnl.gov/search/cmip6/
3. Set filters:
   - Project: CMIP6
   - Experiment: ssp370
   - Variable: pr
   - Frequency: mon
   - Source ID: [select each model]
4. Download files to: data/cmip6_pr_ssp370/[model_name]/

### Option 2: Alternative ESGF Nodes
- DKRZ: https://esgf-data.dkrz.de/search/cmip6/
- IPSL: https://esgf-node.ipsl.upmc.fr/search/cmip6/
- NCI: https://esgf.nci.org.au/search/cmip6/

### Option 3: Cloud-based Access (Advanced)
- Pangeo Cloud: https://pangeo.io/
- Google Cloud: https://cloud.google.com/datasets/cmip6
- AWS Registry: https://registry.opendata.aws/cmip6/

## File Organization:
Save files in the following structure:
```
data/cmip6_pr_ssp370/
├── ACCESS-CM2/
│   ├── pr_Amon_ACCESS-CM2_ssp370_r1i1p1f1_gn_201501-210012.nc
├── BCC-CSM2-MR/
│   ├── pr_Amon_BCC-CSM2-MR_ssp370_r1i1p1f1_gn_201501-210012.nc
└── [etc...]
```

## Notes:
- Choose r1i1p1f1 variant when available
- Some models may have data split across multiple files
- Total download size: ~18 GB
"""
    
    guide_path = '../data/CMIP6_Download_Guide.md'
    os.makedirs(os.path.dirname(guide_path), exist_ok=True)
    
    with open(guide_path, 'w') as f:
        f.write(guide_content)
    
    print(f"\n📄 Download guide created: {guide_path}")

def main():
    print("CMIP6 Data Access Investigation")
    print("=" * 50)
    
    # Check available options
    source_type = check_alternative_sources()
    
    # Create download guide
    create_download_guide()
    
    print("\n" + "=" * 50)
    print("SUMMARY:")
    print("- ESGF automatic download requires registration and credentials")
    print("- Manual download through ESGF web interface is recommended")
    print("- Download guide created with detailed instructions")
    print("- Alternative: Use cloud-based CMIP6 access (Pangeo, Google Cloud)")
    
    print(f"\n📁 Suggested directory structure:")
    print(f"   data/cmip6_pr_ssp370/[model_name]/")

if __name__ == '__main__':
    main() 