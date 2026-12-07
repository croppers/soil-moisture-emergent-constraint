from pathlib import Path
from pandas import read_csv
from pandas.testing import assert_frame_equal
p=Path(__file__).resolve().parent
names={'observation_climatologies.csv':'observation_climatologies_six_products.csv','observation_amplitudes.csv':'observation_inputs_six_products.csv','table_s5_global_cmip6.csv':'table_s5_global_cmip6.csv','regional_statistics.csv':'regional_statistics.csv','smap_qa_and_overpass_sensitivity.csv':'smap_qa_and_overpass_sensitivity.csv'}
for expected, generated in names.items():
    assert_frame_equal(read_csv(p/'expected'/expected),read_csv(p/'generated'/generated),rtol=1e-11,atol=1e-12)
s=read_csv(p/'generated/regional_statistics.csv').set_index('analysis')
t=read_csv(p/'generated/table_s5_global_cmip6.csv').set_index(['n','predictor'])
for x,y in [('absolute','Figure 3 CMIP6'),('normalized','Figure S3 CMIP6')]:
    assert (t.loc[(24,x),'r'],t.loc[(24,x),'p_two_sided']) == (s.loc[y,'r'],s.loc[y,'p_nominal'])
print('Five tables agree. Table S5 and matching figures have identical R and p. See generated/.')
