"""Recompute regional panels from cached source-field reductions, not published figure pixels."""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr,linregress
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated'
OUT.mkdir(exist_ok=True)
D=ROOT/'inputs'
P='#9a3068';W='#117866';G='#4c5961'
COLORS=['#004f9a','#955400','#49652b','#674a92','#ad4500','#2d7540']
MONTH=list('JFMAMJJASOND')
from observations import observation_cycles, summaries
oc, smap_monthly, smap_sensitivity = observation_cycles(ROOT)
ob = summaries(oc)
oc.to_csv(OUT/'observation_climatologies_six_products.csv', index_label='month')
smap_monthly.to_csv(OUT/'smap_monthly_qa_variants.csv', index_label='year_month')
summaries(smap_sensitivity).to_csv(OUT/'smap_qa_and_overpass_sensitivity.csv',index_label='variant')
ob.to_csv(OUT/'observation_inputs_six_products.csv', index_label='product')
bands={k:(ob[k].mean(),ob[k].std(ddof=0)) for k in ['absolute','normalized']}
months=pd.read_csv(D/'cmip6_regional_monthly.csv.gz')
hist=months.query('1980<=year<=2014').groupby(['model','month']).centered_cos.mean().unstack()
future=months.query('2070<=year<=2100').groupby(['model','month']).centered_cos.mean().unstack()
future99=months.query('2070<=year<=2099').groupby(['model','month']).centered_cos.mean().unstack()
assert (hist.shape==future.shape==future99.shape==(24,12))
def mstats(h,f):
 a=h.max(axis=1)-h.min(axis=1)
 return pd.DataFrame({'absolute':a,'normalized':a/h.mean(axis=1),'change':100*(f.mean(axis=1)/h.mean(axis=1)-1)})
c=mstats(hist,future);c99=mstats(hist,future99)
winputs=dict(tuple(pd.read_csv(D/'wusd3_monthly.csv.gz').groupby('model_member', sort=True)))
assert len(winputs)==14 and all(len(z.query('1980<=year<=2014'))==412 and len(z.query('2070<=year<=2099'))==360 for z in winputs.values())
wh=pd.DataFrame({name:z.query('1980<=year<=2014').groupby('month').cos.mean() for name,z in winputs.items()}).T
wf=pd.DataFrame({name:z.query('2070<=year<=2099').groupby('month').cos.mean() for name,z in winputs.items()}).T
w=mstats(wh,wf)
# Original regional WRF derivation used a month-count-weighted mean for annual change.
for name,z in winputs.items():
 w.loc[name,'change']=100*(z.query('2070<=year<=2099').cos.mean()/z.query('1980<=year<=2014').cos.mean()-1)
J=['CanESM5','CanESM5-1','KACE-1-0-G']
depths={'ACCESS-CM2':2.2,'BCC-CSM2-MR':1.75,'CanESM5':10,'CanESM5-1':10,'CESM2':2,'CMCC-CM2-SR5':2.1,'CMCC-ESM2':2.1,'CNRM-CM6-1':1,'CNRM-ESM2-1':1,'EC-Earth3':7,'EC-Earth3-Veg':7,'FGOALS-g3':1.75,'GFDL-ESM4':2,'IPSL-CM6A-LR':.8,'KACE-1-0-G':10,'MIROC6':5,'MPI-ESM1-2-HR':6,'MPI-ESM1-2-LR':6,'MRI-ESM2-0':2,'NorESM2-LM':2,'NorESM2-MM':2,'TaiESM1':1.75,'UKESM1-0-LL':10}
c['depth_cm']=c.index.map(depths)
c.to_csv(OUT/'cmip6_metrics.csv',index_label='model');w.to_csv(OUT/'wusd3_metrics.csv',index_label='model_member')
stats=[]
def corr(name,x,y,b=None):
 z=linregress(x,y)
 d=dict(analysis=name,n=len(x),r=z.rvalue,p_nominal=z.pvalue,raw_mean=np.mean(y),raw_sd=np.std(y),slope=z.slope)
 if b is not None:
  g=np.var(x)/(np.var(x)+b[1]**2);sd=np.std(y)*np.sqrt(1-z.rvalue**2*g)
  d.update(conditioned_mean=np.mean(y)+z.slope*g*(b[0]-np.mean(x)),conditioned_sd=sd,spread_reduction=100*(1-sd/np.std(y)))
 stats.append(d);return d
def corrname(d):
 return f"R = {d['r']:+.2f}; p = {d['p_nominal']:.2g}; n = {d['n']}"
def plots(n,t,sub,ratio=None):
 f,ax=plt.subplots(1,n,figsize=(11.2,5.15),squeeze=False,gridspec_kw={'width_ratios':ratio} if ratio else None)
 f.subplots_adjust(left=.095,right=.96,bottom=.19,top=.76,wspace=.4)
 f.text(.06,.945,t,va='top',fontsize=16,fontweight='bold')
 f.text(.06,.865,sub,va='top',fontsize=9.7,color=G,linespacing=1.4)
 for aa in ax[0]:aa.grid(axis='y',alpha=.17);aa.set_axisbelow(True)
 return f,ax[0]
def save(f,name):
 f.savefig(OUT/(name+'.pdf'));f.savefig(OUT/(name+'.png'),dpi=160);plt.close(f)
def fit(ax,x,y,color,label,marker='o'):
 ax.scatter(x,y,c=color,s=28,alpha=.88,edgecolors='white',linewidths=.3,marker=marker,label=label,zorder=3)
 z=linregress(x,y);xx=np.array([min(x),max(x)]);ax.plot(xx,z.intercept+z.slope*xx,'--',color=color,lw=1.3)
def cycle(ax,a,col,label):
 xx=np.arange(1,13);mu=a.mean(axis=0).to_numpy();sd=a.std(axis=0,ddof=0).to_numpy()
 ax.plot(xx,mu,color=col,label=label,lw=2);ax.fill_between(xx,mu-sd,mu+sd,color=col,alpha=.14)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
f,(a,b)=plots(2,'Figure 2 | Historical soil moisture seasonality','Source-derived regional time series; 24 CMIP6 runs, 14 WUS-D3 runs, six source-derived observation products.\nSMAP V6 uses recommended-quality retrievals on a 0–10 cm equivalent basis.',[1.5,1])
cycle(a,hist,P,'CMIP6 mean ± 1σ');cycle(a,wh,W,'WUS-D3 mean ± 1σ')
for j,k in enumerate(oc):a.plot(np.arange(1,13),oc[k],':',color=COLORS[j],lw=1.5,label=k)
a.set(xticks=range(1,13),xticklabels=MONTH,ylabel='Surface soil moisture (kg m⁻²)',xlabel='Calendar month');a.legend(fontsize=7.4,ncols=2)
b.boxplot([c.absolute,w.absolute,ob.absolute],tick_labels=['CMIP6','WUS-D3','6 obs.\nproducts'],widths=.48);b.set(ylabel='Seasonal amplitude (kg m⁻²)');save(f,'Figure 2')
for label,key,name in [('Figure 3','absolute','Historical seasonal amplitude (kg m⁻²)'),('Figure S3','normalized','Historical seasonal amplitude / mean')]:
 f,(a,b)=plots(2,label+' | Emergent relationship','CMIP6: 2070–2100. WUS-D3: 2070–2099 (complete future years).\nConditioning uses a Gaussian approximation and all six downloaded observation products.',[1.8,1.1])
 lo,sd=bands[key];a.axvspan(lo-sd,lo+sd,color='#cbd3d7',alpha=.45,label='6-product mean ± 1σ')
 for j,(d,pal,nam) in enumerate([(c,P,'CMIP6'),(w,W,'WUS-D3')]):
  k=corr(label+' '+nam,d[key],d.change,bands[key]);fit(a,d[key],d.change,pal,nam+': '+corrname(k),'s' if j else 'o')
  b.errorbar(j-.12,k['raw_mean'],yerr=k['raw_sd'],color=pal,mfc='white',fmt='o',capsize=3,label='Unconstrained' if not j else None)
  b.errorbar(j+.12,k['conditioned_mean'],yerr=k['conditioned_sd'],color=pal,fmt='*',capsize=3,label='Conditioned' if not j else None)
 a.set(xlabel=name,ylabel='Change in mean soil moisture (%)');a.legend(fontsize=7.6,loc='lower left')
 b.set(xlim=(-.5,1.5),xticks=[0,1],xticklabels=['CMIP6','WUS-D3'],ylabel='Change in mean soil moisture (%)');b.legend(fontsize=8)
 save(f,label)
f,ax=plots(2,'Figure 4 | Top layer depth and soil moisture','Layer depths are Table S1 metadata; soil moisture metrics are independently calculated for 23 documented CMIP6 models.')
dd=c.dropna(subset=['depth_cm'])
for k,(key,yl) in enumerate([('absolute','Historical amplitude (kg m⁻²)'),('change','Change in mean soil moisture (%)')]):
 a=ax[k]; z=corr('Figure 4 '+key,dd.depth_cm,dd[key]);q=corr('Figure 4 exclude three '+key,dd.drop(J).depth_cm,dd.drop(J)[key])
 fit(a,dd.depth_cm,dd[key],P,corrname(z)); a.scatter(dd.loc[J].depth_cm,dd.loc[J,key],marker='D',color='#532342',label='Three driest models')
 a.set(xlabel='Native top soil layer depth (cm)',ylabel=yl)
 a.legend(fontsize=8,loc='best')
save(f,'Figure 4')
# Pair 14 matching driving realizations, using the separately downloaded alternate global runs.
runs=[k.split('_')[0] for k in w.index]
model_lookup={i.lower():i for i in c.index}
paired=c99.loc[[model_lookup[k] for k in runs]].copy()
aliases = pd.read_csv(D/'matched_parents_monthly.csv.gz')
for model,member in [('MPI-ESM1-2-HR','r7i1p1f1'),('MPI-ESM1-2-LR','r7i1p1f1'),('UKESM1-0-LL','r2i1p1f2')]:
 old=aliases[aliases.source.str.startswith(f'{model}-{member}-historical-')]
 new=aliases[aliases.source.str.startswith(f'{model}-{member}-ssp370-')].query('year<=2099')
 assert len(old)==420 and len(new)==360
 hc=old.groupby('month').centered_cos.mean();fc=new.groupby('month').centered_cos.mean();v=mstats(hc.to_frame().T,fc.to_frame().T).iloc[0]
 paired.loc[model,['absolute','normalized','change']]=v.values
paired['member']=[i.split('_')[1] for i in w.index]
paired.to_csv(OUT/'cmip6_parent_realization_metrics.csv',index_label='model')
f,(a,)=plots(1,'Figure S4 | Matched CMIP6 and WUS-D3 realizations','Uses 14 shared driving realizations, including MPI r7 and UKESM r2. Both future windows end in 2099.')
for k in range(14):
 a.plot([paired.absolute.iloc[k],w.absolute.iloc[k]],[paired.change.iloc[k],w.change.iloc[k]],c='#84949b',alpha=.48,lw=.8)
for d,pal,lab in [(paired,P,'CMIP6'),(w,W,'WUS-D3')]:
 z=corr('Figure S4 '+lab,d.absolute,d.change)
 fit(a,d.absolute,d.change,pal,lab+': '+corrname(z),'o' if lab=='CMIP6' else 's')
a.set(xlabel='Historical soil moisture seasonal amplitude (kg m⁻²)',ylabel='Change in mean soil moisture (%)');a.legend(fontsize=8,loc='best');save(f,'Figure S4')
f,(a,b)=plots(2,'Figure S7 | Seasonal decomposition','24 CMIP6 simulations. Calendar-month means: 2070–2100 versus 1980–2014; two-sided nominal p-values.')
delm=100*(future/hist-1);ps=[]
for k in range(1,13):
 z=corr(f'Figure S7 month {k:02}',c.absolute,delm[k]);ps.append(z)
xx=np.arange(1,13)
a.bar(xx,[q['r'] for q in ps],color=[P if q['p_nominal']<.05 else '#9eaab0' for q in ps]);a.axhline(0,c='#777777',lw=.7)
a.set(xticks=xx,xticklabels=MONTH,ylim=(-1,1),ylabel='Correlation with historical amplitude (R)',xlabel='Calendar month')
norm=Normalize(c.absolute.min(),c.absolute.max());cmap=plt.get_cmap('viridis')
for m,z in delm.iterrows():b.plot(xx,z,color=cmap(norm(c.loc[m,'absolute'])),alpha=.65,lw=.8)
b.plot(xx,delm.mean(axis=0),color='black',lw=2,label='CMIP6 mean');b.legend(fontsize=8)
b.set(xticks=xx,xticklabels=MONTH,ylabel='Change in monthly soil moisture (%)',xlabel='Calendar month')
bar=f.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=b,pad=.02);bar.set_label('Historical amplitude (kg m⁻²)',fontsize=8)
save(f,'Figure S7')
f,(a,b)=plots(2,'Figure S8 | Change in seasonal amplitude','24 CMIP6 simulations; historical 1980–2014 and future 2070–2100.')
fa=future.max(axis=1)-future.min(axis=1);chg=fa-c.absolute
q=corr('Figure S8 change in amplitude',c.absolute,chg);corr('Figure S8 amplitude change vs mean change',chg,c.change)
a.scatter(c.absolute,fa,color=P,s=28);span=[min(c.absolute.min(),fa.min()),max(c.absolute.max(),fa.max())];a.plot(span,span,':',color=G,label='1:1');a.legend(fontsize=8)
a.set(xlabel='Historical amplitude (kg m⁻²)',ylabel='Future amplitude (kg m⁻²)')
fit(b,c.absolute,chg,P,corrname(q));b.axhline(0,color=G,lw=.75);b.legend(fontsize=8);b.set(xlabel='Historical amplitude (kg m⁻²)',ylabel='Future minus historical amplitude (kg m⁻²)')
save(f,'Figure S8')
rows=[]
for tag,d in [('All global CMIP6',c),('Global CMIP6 excluding three',c.drop(J))]:
 for p in ['absolute','normalized']:
  q=corr('Table S5 '+tag+' '+p,d[p],d.change,bands[p])
  rows.append({'ensemble':'Global CMIP6','subset':tag,'predictor':p,'n':len(d),'r':q['r'],'p_two_sided':q['p_nominal'],'six_product_spread_reduction_pct':q['spread_reduction'],'obs_mean':bands[p][0],'obs_sd':bands[p][1]})
pd.DataFrame(rows).to_csv(OUT/'table_s5_global_cmip6.csv',index=False)
pd.DataFrame(stats).to_csv(OUT/'regional_statistics.csv',index=False)
