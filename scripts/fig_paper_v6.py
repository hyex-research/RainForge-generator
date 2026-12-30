#!/usr/bin/env python3
"""Rebuild the manuscript and supplement figures from the registered archive."""
import argparse
import json
import os
import sys
import string
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import NullFormatter, FixedLocator, MultipleLocator, ScalarFormatter
from cv_blocked import _core
from paper_v6_data import REGISTRY, PAPER, ROOT, Sources, NAMES, MODELS, MODES, rel, sha

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':7.6,'axes.titlesize':8.5,
    'axes.labelsize':7.6,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':0.65,
    'axes.spines.right':False,'axes.spines.top':False,'lines.linewidth':1.25,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.labelpad':2.5,'legend.frameon':False,
    'legend.fontsize':7.4,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'pdf.use14corefonts':False,'svg.hashsalt':'RainForge','savefig.dpi':600,'axes.axisbelow':True})
OBS,RF,NA,GR,PL,RED='#254964','#d65c13','#00867d','#707b84','#8955ac','#bd3e57'
COLORS=[RF,NA,PL,GR]
REG=[NA,'#b86a00','#2668b3']
letters=string.ascii_lowercase
W=7.10


def grid(n,m,height,left=.078,right=.978,bottom=.22,top=.88,ws=.36,hs=.52):
    fig,axes=plt.subplots(n,m,figsize=(W,height),squeeze=False)
    fig.subplots_adjust(left=left,right=right,bottom=bottom,top=top,wspace=ws,hspace=hs)
    return fig,axes


def title(ax,i,label,sz=8.4):
    # Anchor to the rendered label so even (i) and (m) have the same gap.
    tag = ax.text(0, 1.055, f'({letters[i]})', transform=ax.transAxes, va='bottom',
                  weight='bold', size=sz)
    ax.annotate(label, (1, 0), xycoords=tag, xytext=(3, 0),
                textcoords='offset points', va='bottom', weight='normal',
                size=sz, annotation_clip=False)
    ax.grid(axis='y',lw=.45,color='#dee3e6')


def legend(fig,labels,colors,styles=None,markers=None,y=.005,ncol=None,size=7.5):
    styles=styles or ['-']*len(labels)
    markers=markers or ['']*len(labels)
    handles=[Line2D([],[],color=c,ls=s,marker=m,lw=1.45,ms=4)
             for c,s,m in zip(colors,styles,markers)]
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,y),
               ncol=ncol or len(labels),fontsize=size,columnspacing=1.4,handletextpad=.55)


def band(ax,x,y,lo,hi,color,ls='-',marker='',alpha=.18):
    ax.fill_between(x,lo,hi,color=color,alpha=alpha,lw=0)
    ax.plot(x,y,color=color,ls=ls,marker=marker,ms=3)


def ticks(ax,xx):
    assert np.all(np.asarray(xx)>0)
    ax.set_xscale('log')
    ax.set_xticks(xx,labels=xx)
    ax.xaxis.set_minor_locator(FixedLocator([]))


def cat(src,r):
    return pd.read_parquet(src.path(src.project(r)/'states/catalogs/event_catalog_with_types_v001.parquet'))


def cube(src,r):
    return xr.open_dataset(src.path(f'data/processed/{r}_hourly.nc')).precipitation


def pipeline(src):
    from fig_workflow_v6 import workflow
    return workflow(src, cat(src, 'europe'), cube(src, 'europe'), W)


def study(src):
    import cartopy.crs as ccrs
    import cartopy.feature as cf
    import cartopy
    for p in (cartopy.config['data_dir']/'shapefiles/natural_earth/physical').glob('ne_110m_*'):
        if p.suffix in ['.shp','.shx','.dbf','.prj'] and ('coastline' in p.name or 'land' in p.name):
            # Record machine-independent names and hashes for the local basemap.
            src.map_hashes[p.name]=sha(p)
    fig,axes=grid(2,2,4.7,.091,.97,.177,.922,.30,.62)
    axes[0,0].remove()
    ax=fig.add_subplot(2,2,1,projection=ccrs.PlateCarree())
    ax.set_extent([-180,180,-60,85],crs=ccrs.PlateCarree())
    ax.set_aspect('auto')
    ax.add_feature(cf.LAND.with_scale('110m'),facecolor='#dce2e5')
    ax.coastlines(resolution='110m',lw=.28,color='#818a94')
    axes[0,0]=ax
    for j,l in enumerate(['Study regions','Monthly climatology','Normalized diurnal rainfall cycle','Wet-hour intensity']):
        title(axes.flat[j],j,l)
    b,c,d=axes[0,1],axes[1,0],axes[1,1]
    for (r,name),color in zip(NAMES.items(),REG):
        v=cube(src,r)
        lon,lat=float(v.lon.mean()),float(v.lat.mean())
        ax.add_patch(Rectangle((lon-1.5,lat-1.5),3,3,fc=color))
        ax.plot(lon,lat,'o',ms=6,color=color,mec='white',mew=.75)
        dm=v.mean(('lon','lat')).to_series()
        month=dm.resample('MS').sum()
        b.plot(range(1,13),month.groupby(month.index.month).mean(),'-o',ms=2.8,color=color)
        q=dm.groupby((dm.index.hour+round(lon/15))%24).mean()
        c.plot(q/q.mean(),'-o',ms=2.8,color=color)
        x=v.values.ravel()
        wet=np.sort(x[x>.1])
        idx=np.unique(np.geomspace(1,len(wet),500).astype(int))-1
        assert len(wet) and wet[0] > 0
        d.loglog(wet[::-1][idx],(idx+1)/len(wet),color=color)
    d.tick_params(labelsize=8)
    b.set(xlabel='Month',ylabel='Rainfall (mm/month)',xticks=range(1,13))
    c.axhline(1,color=GR,lw=.7,ls='--')
    c.set(xlabel='Local solar time (h)',ylabel='Rate / daily mean rate',xticks=[0,4,8,12,16,20,23])
    d.set(xlabel='Intensity (mm/h)',ylabel='Exceedance probability')
    legend(fig,list(NAMES.values()),REG,markers=['o']*3)
    return fig,axes


def compare(src):
    fig,axes=grid(1,3,3.33,.222,.976,.235,.88,.19)
    labels=['Monthly RMSE','Diurnal RMSE','Wet intensity KS','Intensity ACF RMSE','Event duration KS','Event rainfall KS','Dry-spell KS','Variogram RMSE']
    for j,(r,name) in enumerate(NAMES.items()):
        ax=axes[0,j]
        scores=[]
        for k,run in enumerate(['R3','naive','markov','nsrp']):
            m=src.metrics(r,MODELS[run])
            d=_core(m)
            x=[d[key] for key in ('monthly_rmse_rel','diurnal_rmse','hourly_intensity_ks','acf_intensity_rmse','event_duration_ks','event_volume_ks','dry_spell_ks')]+[m['scores']['variogram_rmse']['mean']]
            scores.append(x)
            ax.scatter(x,np.arange(8)+(k-1.5)*.177,c=COLORS[k],s=11,marker='os^D'[k],lw=0)
        ax.set(yticks=range(8),yticklabels=labels if j==0 else [],ylim=(7.55,-.55),xlabel='Error',xscale='log')
        title(ax,j,name)
        ax.set_xlim(.005,42)
        assert all(.005<v<42 for sc in scores for v in sc)
        ax.set_xticks([.01,.1,1,10],['0.01','0.1','1','10'])
        ax.grid(axis='x',color='#e2e6e9',lw=.5)
    legend(fig,['RainForge','Naive resampling','Markov','NSRP'],COLORS,['none']*4,'os^D')
    return fig,axes


def ablate(src):
    fig,axes=grid(2,3,4.4,.09,.97,.212,.917,.32,.67)
    colors=[NA,PL,'#bc4972',OBS,GR]
    dep=src.csv('dependence')
    for j,(r,name) in enumerate(NAMES.items()):
        ax=axes[0,j]
        scores=[]
        for run in list(MODELS)[:6]:
            d=_core(src.metrics(r,MODELS[run]))
            scores.append([d[k] for k in ('monthly_rmse_rel','diurnal_rmse','event_duration_ks','dry_spell_ks')])
        for k,row in enumerate(np.array(scores[1:])/scores[0]):
            ax.scatter(np.arange(4)+(k-2)*.138,row,c=colors[k],s=14,marker='os^DX'[k],lw=0)
        ax.set(xticks=range(4),xticklabels=['Month','Hour','Duration','Dry'],yscale='log',ylim=(.45,14),xlim=(-.49,3.49))
        ax.set_yticks([.5,1,2,5,10],['0.5','1','2','5','10'])
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.axhline(1,color=GR,ls='--',lw=.8,zorder=-1)
        title(ax,j,name)
        ax=axes[1,j]
        v=dep[(dep.region==r)&(dep.setting=='out_of_sample')&(dep.level=='event')&(dep.stat=='heavy_after_heavy')].set_index('run')
        for k,run in enumerate(['obs','cv_full','cv_notrans']):
            a=v.loc[run]
            ax.errorbar(k,a.value,yerr=[[a.value-a.ci_lo],[a.ci_hi-a.value]],fmt='o',capsize=3,color=[GR,RF,OBS][k],ms=4)
        ax.set(xticks=range(3),xticklabels=['Observed','Full','No trans.'],xlim=(-.45,2.45))
        ax.margins(y=.22)
        title(ax,3+j,'Withheld years')
    axes[0,0].set_ylabel('Error / full-model error')
    axes[1,0].set_ylabel('P(heavy | heavy)')
    legend(fig,['No monthly conditioning','No joint attributes','No alignment','No transitions','Naive resampling'],colors,['none']*5,'os^DX',size=7.1,ncol=3)
    return fig,axes


def cross_validation(src):
    fig,axes=grid(3,3,6.2,.104,.969,.135,.942,.44,.64)
    cv=src.csv('cv_bands')
    bias=src.csv('cross_validation',src.sd)
    colors=[OBS,NA,RF,PL]
    for i,(r,name) in enumerate(NAMES.items()):
        for j,stat in enumerate(['monthly','diurnal']):
            ax=axes[i,j]
            v=cv[(cv.region==r)&(cv.scheme=='full')&(cv.stat==stat)]
            key='monthly_climatology' if j==0 else 'diurnal_occurrence'
            top=max(v.obs.max(),v.eq_hi.max())*1.07
            ax.plot([0,top],[0,top],ls='--',lw=.8,color=GR)
            for f,color in enumerate(colors,1):
                b=v[v.fold==f]
                y=src.metrics(r,'cv_full',f)['distribution'][key]['sim_band']['mean']
                ax.vlines(b.obs,b.eq_lo,b.eq_hi,color=color,lw=.7,alpha=.8)
                ax.scatter(b.obs,y,s=6,color=color,lw=0,marker='os^D'[f-1])
            ax.set(xlim=(0,top),ylim=(0,top),xlabel='Observed (mm/h)' if not j else 'Observed',ylabel='Simulated (mm/h)' if not j else 'Simulated')
            title(ax,i*3+j,name if j==0 else 'Diurnal occurrence')
        ax=axes[i,2]
        y=bias[bias.region==name].wet_fraction_pbias_pct
        ax.axhline(0,lw=.8,color=GR)
        ax.bar(np.arange(4),y,color=colors,width=.56)
        ax.set(xticks=range(4),xticklabels=['1','2','3','4'],xlabel='Fold',ylabel='Relative bias (%)',ylim=(-18,18))
        title(ax,i*3+2,'Wet-cell-hour fraction')
    legend(fig,[f'{k+1}   {2001+6*k}–{2006+6*k}' for k in range(4)],colors,['none']*4,'os^D')
    return fig,axes


def idf(src):
    # Match the visual conventions of paper_figures_regions.fig_idf (v5).
    # All estimates and interval endpoints come from the registered R3 run.
    fig,axes=grid(1,3,2.93,.071,.985,.232,.867,.19)
    periods=[2,10,50]
    durations=[1,3,6,12,24]
    assert min(durations)>0
    colors=plt.cm.viridis(np.linspace(0,.8,len(periods)))
    d=src.csv('idf_cells')
    for j,(r,name) in enumerate(NAMES.items()):
        ax=axes[0,j]
        for T,color in zip(periods,colors):
            a=d[(d.region==r)&(d.run=='R3')&(d.T_yr==T)&(d.duration_h<=24)].sort_values('duration_h')
            assert a.duration_h.tolist()==durations
            ax.fill_between(a.duration_h,a.sim24_lo,a.sim24_hi,color=color,alpha=.25,lw=0)
            ax.plot(a.duration_h,a.sim24_mean,'--',color=color,lw=1.1)
            ax.errorbar(a.duration_h,a.obs,yerr=[a.obs-a.obs_ci_lo,a.obs_ci_hi-a.obs],
                        fmt='o-',color=color,lw=1.65,ms=3,elinewidth=.85,capsize=2.1,capthick=.85)
        ax.set_xscale('log')
        ax.set_xticks(durations,labels=durations)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MultipleLocator(20))
        title(ax,j,name)
        ax.spines[['top','right']].set_visible(True)
        ax.grid(which='both',axis='both',ls=':',lw=.65,color='#b0b0b0',alpha=.4)
        ax.tick_params(labelsize=6.6)
        ax.set_xlabel('Duration (h)')
    axes[0,0].set_ylabel('Return level — depth (mm)')
    handles=[Line2D([],[],color=c,lw=1.65,label=f'T = {T} yr') for T,c in zip(periods,colors)]
    handles.extend([
        Line2D([],[],color='black',lw=1.65,marker='o',ms=4.2,label='Observed (5–95% interval)'),
        Line2D([],[],color='black',lw=1.1,ls='--',label='Synthetic 24-yr records, mean'),
        Patch(fc='gray',alpha=.3,label='Synthetic 5–95%')])
    fig.legend(handles=handles,loc='lower center',ncol=6,fontsize=6.4,columnspacing=1.55,
               handletextpad=.6,bbox_to_anchor=(.5,.004))
    return fig,axes


def areal(src):
    fig,axes=grid(2,3,4.75,.083,.765,.218,.923,.37,.63)
    evt=src.evt()
    for j,(r,name) in enumerate(NAMES.items()):
        ax=axes[0,j]
        m=src.metrics(r,MODELS['R3'])['extremes']['duration_maxima']
        x=m['durations']
        for k,color,style in [('obs_year_band',OBS,'-'),('sim_band',RF,'--')]:
            b=m[k]
            band(ax,x,b['mean'],b['lo'],b['hi'],color,style)
        ax.plot(x,m['obs'],'x',color=OBS,ms=4)
        ticks(ax,x)
        ax.set(xlabel='Duration (h)',ylim=(0,None))
        title(ax,j,name,7.9)
        ax=axes[1,j]
        v=evt[r]['return_levels']
        x=list(map(int,v))
        y=pd.DataFrame(v).T
        lo,hi=np.array(y.ci90.tolist()).T
        band(ax,x,y.pot.astype(float),lo,hi,RF)
        ax.plot(x,y.obs_gumbel,'--',color=PL)
        ax.axhline(evt[r]['obs_record_areal'],color=OBS,ls=':',lw=1)
        ticks(ax,[2,10,100,1000])
        ax.set(xlabel='Return period (yr)',ylim=(0,None))
        title(ax,3+j,name,7.9)
    axes[0,0].set_ylabel('Annual maximum (mm)')
    axes[1,0].set_ylabel('24 h depth (mm)')
    ax=fig.add_axes([.797,.453,.183,.274])
    t=evt['amazon']['field_synthesis']['1000']
    z=np.load(src.path(t['npz']))
    im=ax.imshow(z['depth'][0],origin='lower' if z['y'][0]<z['y'][-1] else 'upper',interpolation='none',cmap='viridis')
    ax.set(xticks=[],yticks=[])
    title(ax,6,'Amazon',7.9)
    ax.set_xlabel('1000-year storm')
    fig.colorbar(im,cax=fig.add_axes([.797,.36,.183,.014]),orientation='horizontal',label='24 h depth (mm)')
    legend(fig,['Observed mean','Simulated mean','Record maximum','POT','Gumbel','Observed record'],[OBS,RF,OBS,RF,PL,OBS],['-','--','none','-','--',':'],['','','x','','',''],ncol=3)
    return fig,axes



def similarity(src):
    fig,axes=grid(1,2,2.65,.104,.97,.241,.846,.27)
    x=src.csv('novelty')
    for j,(key,label) in enumerate([('full','All windows'),('wet-window','Wet windows')]):
        ax=axes[0,j]
        for k,run in enumerate(['R3','naive']):
            d=x[(x.run==run)&(x.window==key)].set_index('region').loc[list(NAMES)]
            ax.bar(np.arange(3)+(k-.5)*.33,d.flagged_pct,width=.32,color=COLORS[k])
        ax.set(xticks=range(3),xticklabels=list(NAMES.values()))
        title(ax,j,label)
    axes[0,0].set_ylabel('Flagged windows (%)')
    legend(fig,['RainForge','Naive resampling'],COLORS[:2],['none']*2,'ss')
    return fig,axes


def cycles(src):
    fig,axes=grid(2,3,4.68,.095,.968,.177,.927,.4,.69)
    mc=src.csv('equal_length_insample')
    q=src.csv('intensity_quantiles_eq')
    for j,(r,name) in enumerate(NAMES.items()):
        ax=axes[0,j]
        b=mc[(mc.region==r)&(mc.run=='R3')&(mc.stat=='monthly')]
        v=src.metrics(r,MODELS['R3'])['distribution']['monthly_climatology']
        ob=v['obs_year_band']
        band(ax,b.element,b.obs,ob['lo'],ob['hi'],OBS,'-','o',.12)
        band(ax,b.element,v['sim_band']['mean'],b.eq_lo,b.eq_hi,RF,'--','',.32)
        ax.set(xlabel='Month',xticks=[1,3,5,7,9,11],ylim=(0,None))
        title(ax,j,name)
        a=q[q.region==r]
        ax=axes[1,j]
        ax.vlines(np.arange(3)+.075,a.eq_lo,a.eq_hi,lw=2,color=RF)
        ax.scatter(np.arange(3)+.075,a.eq_mean,s=14,color=RF,marker='s')
        ax.scatter(np.arange(3)-.075,a.obs,s=15,color=OBS)
        ax.set(xlabel='Percentile',xticks=range(3),xticklabels=['90','99','99.9'],xlim=(-.45,2.45),ylim=(0,None))
        title(ax,3+j,name)
    axes[0,0].set_ylabel('Mean rate (mm/h)')
    axes[1,0].set_ylabel('Wet intensity (mm/h)')
    legend(fig,['Observed','Simulated'],[OBS,RF],['-','--'],'os')
    return fig,axes


def timing(src):
    fig,axes=grid(3,4,5.92,.067,.981,.135,.941,.49,.63)
    metrics=src.csv('r7_metrics',src.timing)
    curves=src.csv('r7_phase_restored_curves',src.timing)
    colors=[OBS,RF,NA,PL]
    for j,(r,name) in enumerate(NAMES.items()):
        c=cat(src,r)
        ax=axes[j,0]
        ins=ax.inset_axes([.48,.56,.49,.41])
        for k,run in enumerate(['obs',MODELS['R3'],'phase_conditioned_timing_R7']):
            df=c if k==0 else pd.read_parquet(src.path(src.run(r,run)/'members/events.parquet'))
            prev=df.end_time.shift() if not k else df.groupby('member').end_time.shift()
            gaps=((df.start_time-prev)/pd.Timedelta(hours=1)-1).dropna().to_numpy()
            assert gaps.min()>=13
            xx=np.arange(13,74,3)
            freq=np.histogram(gaps[gaps<73],xx)[0]/len(gaps)
            ax.stairs(freq,xx,lw=1,color=colors[k],ls=['-','--',':'][k])
            ins.plot(np.sort(gaps),np.arange(1,len(gaps)+1)/len(gaps),lw=.8,color=colors[k])
        ticks(ins,[20,200])
        ins.set_yticks([0,1])
        ins.tick_params(labelsize=5.8,pad=.5,length=1.6)
        ax.set(xlim=(13,73),xticks=[13,30,50,72],xlabel='Dry gap (h)')
        title(ax,4*j,name,7.7)
        ax=axes[j,1]
        m=metrics[metrics.region==r].set_index(['run','metric'])
        for i,stat in enumerate(['events_per_yr','event_duration_mean_h']):
            for k,run in enumerate(['obs','R3','R7']):
                h=m.loc['R3' if not k else run,stat]['obs' if not k else 'value']
                ax.bar(i+(k-1)*.24,h,.223,color=colors[k])
        ax.set(xticks=[0,1],xticklabels=['Events/yr','Hours'],ylim=(0,110))
        title(ax,4*j+1,'Count and length',7.7)
        ax=axes[j,2]
        for k,curve in enumerate(['observed','R3 actual','R7 actual','R7 phase-restored']):
            v=curves[(curves.region==r)&(curves.curve==curve)]
            ax.plot(v.hour,v.occurrence,color=colors[k],ls=['-','--',':','-.'][k],lw=1.3)
        ax.set(xlabel='UTC hour',xticks=[0,6,12,18,23])
        title(ax,4*j+2,'Occurrence',7.7)
        ax=axes[j,3]
        path=src.run(r,'phase_conditioned_timing_R7')/'members'
        z=np.load(src.path(path/'hourly.npz'))
        wet=z['dm']>.1
        tok=pd.read_parquet(src.path(path/'tokens.parquet'))
        sh=c.set_index('event_id').start_hour
        off=(tok.start_idx-tok.inst_source_event_id.map(sh)+12)%24-12
        weights=[wet[int(v.member),int(v.start_idx):int(v.start_idx+v.hours_written)].sum() for v in tok.itertuples()]
        h=np.bincount(off.abs().astype(int),weights=weights,minlength=13)
        ax.bar(range(13),100*h/h.sum(),color=NA,width=.82)
        assert h.max()/h.sum()<.32
        ax.set(xlabel='Absolute offset (h)',xticks=[0,3,6,9,12],ylim=(0,32))
        title(ax,4*j+3,'Wet hours (%)',7.7)
    legend(fig,['Observed','Aligned','Phase-conditioned','Re-binned'],colors,['-','--',':','-.'])
    return fig,axes


def templates(src):
    fig,axes=grid(3,9,4.13,.036,.889,.033,.813,.10,1.39)
    evt=src.evt()
    for j,(r,name) in enumerate(NAMES.items()):
        fs=evt[r]['field_synthesis']['100']
        z=np.load(src.path(fs['npz']))
        e=cat(src,r).nlargest(1,'peak24_areal').iloc[0]
        v=cube(src,r).sel(time=slice(e.start_time,e.end_time)).values.astype(float)
        s=v.mean((1,2))
        win=min(24,len(s))
        sums=np.convolve(s,np.ones(win),'valid')
        start=np.argmax(sums)
        scale=fs['target_areal']/sums.max()
        original=v[start:start+win].sum(0)*scale
        assert np.allclose(z['depth'].mean(axis=(1,2)),fs['target_areal'],rtol=1e-4)
        fields=[original,*z['depth'][:8]]
        for k,(ax,field) in enumerate(zip(axes[j],fields)):
            im=ax.imshow(field,origin='lower' if z['y'][0]<z['y'][-1] else 'upper',cmap='Blues',
                         interpolation='none',aspect='auto',vmin=0,vmax=np.max(fields))
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(.35)
            if not k:
                lab=f'{e.start_time:%Y-%m-%d}\nScaled ×{scale:.2f}'
            else:
                a=fs['templates'][k-1]
                lab=(a['start_time'][:10]+f"\n{a['shift_deg_y']:+.1f}, {a['shift_deg_x']:+.1f}°\n×{a['scale_factor']:.2f}")
            ax.set_title(lab,fontsize=6.15,pad=3)
        pos=axes[j,0].get_position()
        fig.text(.036,pos.y1+.130,f'({letters[j]})',weight='bold',fontsize=8.3)
        fig.text(.069,pos.y1+.130,name,weight='normal',fontsize=8.3)
        cb=fig.colorbar(im,cax=fig.add_axes([.903,pos.y0,.012,pos.height]))
        cb.ax.tick_params(labelsize=6.4)
        cb.set_label('Depth (mm)',size=6.6)
    return fig,axes


def mappings(src):
    fig,axes=grid(4,3,7.60,.093,.97,.102,.952,.38,.66)
    x=src.tails()
    for j,(r,name) in enumerate(NAMES.items()):
        a=x[x.region==name].set_index('mapping').loc[list(MODES)]
        ax=axes[0,j]
        for k,(_,v) in enumerate(a.iterrows()):
            ax.plot([1,3,6,12,24,48],[v[str(i)+'h'] for i in [1,3,6,12,24,48]],
                    marker='os^D'[k],ms=3,color=[OBS,RF,NA,PL][k])
        ticks(ax,[1,3,6,12,24,48])
        ax.set(xlabel='Duration (h)',ylim=(-3,37))
        title(ax,j,name)
        ax=axes[1,j]
        for k,(_,v) in enumerate(a.iterrows()):
            ax.bar(np.arange(3)+(k-1.5)*.196,[v.share_48eq2x24_pct,v.repeated_day_pct,v.repeated_hour_pct],
                   .185,color=[OBS,RF,NA,PL][k])
        ax.set(xticks=range(3),xticklabels=['Ratio ≈ 2','Lag 24 h','Lag 1 h'],ylim=(0,10))
        title(ax,j+3,'Repetition')
        ax=axes[2,j]
        v=a.loc['native']
        ax.bar(range(4),[v.drop_pct,v.overlap_next_pct,v.interleaved_pct,v.lost_hours_pct],color=[RF,RF,RF,GR],width=.64)
        ax.set(xticks=range(4),xticklabels=['Trim','Overlap','Split','Loss'],ylim=(0,100))
        title(ax,j+6,'Native placement')
    for j,(label,metric) in enumerate([('Source counts','distinct'),('Wet bias (%)','wet_fraction_pbias_pct'),('Diurnal RMSE','diurnal_rmse')]):
        ax=axes[3,j]
        for k,(mode,color) in enumerate(zip(MODES,[OBS,RF,NA,PL])):
            m=x[x.mapping==mode]
            inds=np.arange(3)+(k-1.5)*.20
            ax.bar(inds,m[metric],width=.19,color=color)
            if j==0:
                ax.scatter(inds,m.effective,marker='_',color='white',s=14,zorder=4)
        ax.axhline(0,color=GR,lw=.5)
        ax.set_xticks(range(3),[name.replace(" ","\n") for name in NAMES.values()],
                      fontsize=7,weight='normal')
        title(ax,j+9,label)
    axes[0,0].set_ylabel('IDF bias (%)')
    axes[1,0].set_ylabel('Frequency (%)')
    axes[2,0].set_ylabel('Share (%)')
    legend(fig,list(MODES.values()),[OBS,RF,NA,PL],markers='os^D')
    return fig,axes


def spatial(src):
    fig,axes=grid(6,3,8.38,.094,.974,.093,.955,.31,.70)
    arf,corr=src.csv('arf'),src.csv('corr')
    for j,(r,name) in enumerate(NAMES.items()):
        for i,side in enumerate([3,6,9]):
            ax=axes[i,j]
            for k,h in enumerate([1,6,24,72]):
                v=arf[(arf.region==r)&(arf.domain_deg==side)&(arf.duration_h==h)]
                x=v.side_cells
                color=[OBS,RF,NA,PL][k]
                band(ax,x,v.arf_syn,v.obs_year_p05,v.obs_year_p95,color,'-','',.12)
                ax.plot(x,v.arf_obs,ls='none',marker='o',ms=2.4,color=color)
            ticks(ax,[1,3,10,30,side*10] if side>3 else [1,3,10,30])
            ax.set(ylim=(0,1.08),xlim=(.85,105))
            title(ax,3*i+j,f'{name}   {side}°',7.8)
            if not j:
                ax.set_ylabel('ARF')
            if i==2:
                ax.set_xlabel('Square side (cells)')
            ax=axes[i+3,j]
            for h,color in [(24,NA),(72,PL)]:
                v=corr[(corr.region==r)&(corr.domain_deg==side)&(corr.total_h==h)]
                ax.plot(v.distance_km,v.corr_syn,color=color)
                ax.plot(v.distance_km,v.corr_obs,ls='none',marker='o',ms=3.5,color=color)
            ax.set(ylim=(-.03,1.03),xlim=(0,340))
            title(ax,3*i+9+j,f'{name}   {side}°',7.8)
            if not j:
                ax.set_ylabel('Correlation')
            if i==2:
                ax.set_xlabel('Distance (km)')
    legend(fig,['1 h','6 h','24 h','72 h','Observed','Simulated'],[OBS,RF,NA,PL,GR,GR],
           ['-','-','-','-','none','-'],['','','','','o',''])
    return fig,axes


FIGS=dict(fig_pipeline_flow=pipeline,fig_study_area=study,fig_regions_baselines=compare,
          fig_regions_ablation=ablate,fig_regions_cv=cross_validation,fig_regions_idf=idf,
          fig_areal_evt=areal,fig_regions_novelty=similarity,fig_regions_extremes=cycles,
          fig_timing=timing,fig_design_before_after=templates,fig_regions_tail=mappings,fig_spatial=spatial)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--registry',type=Path,default=REGISTRY)
    ap.add_argument('--out',type=Path,default=PAPER/'figures')
    ap.add_argument('--only',nargs='+',choices=list(FIGS))
    args=ap.parse_args()
    qa=args.out.parent/'audit/figure_qa'
    qa.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    f=qa.parent/'figure_sources.json'
    manifest=json.loads(f.read_text()) if args.only and f.exists() else {}
    helper=Path(os.environ.get('NATURE_FIGURE_SCRIPTS',Path.home()/'.agents/skills/nature-figure/scripts'))
    if (helper/'audit_panel_alignment.py').exists():
        sys.path.insert(0,str(helper))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    else:
        require_matplotlib_panel_alignment=None
    for key in args.only or FIGS:
        print(key,flush=True)
        src=Sources(args.registry)
        src.map_hashes={}
        fig,axes=FIGS[key](src)
        fig.canvas.draw()
        if require_matplotlib_panel_alignment:
            require_matplotlib_panel_alignment(fig,axes=list(axes.flat),json_out=qa/(key+'.alignment.json'))
        else:
            print('Install nature-figure for the optional alignment report.')
        outputs={}
        for ext in ['.pdf','.png','.svg']:
            dest=args.out/(key+ext)
            opts=dict(metadata={'CreationDate':None,'ModDate':None}) if ext=='.pdf' else (dict(metadata={'Date':None}) if ext=='.svg' else {})
            fig.savefig(dest,dpi=600,**opts)
            outputs[dest.name]=sha(dest)
        plt.close(fig)
        sources=[Path(__file__).resolve(),ROOT/'scripts/paper_v6_data.py',ROOT/'scripts/cv_blocked.py']
        if key=='fig_pipeline_flow':
            sources.append(ROOT/'scripts/fig_workflow_v6.py')
        manifest[key]=dict(function=FIGS[key].__name__,inputs=src.manifest(),basemap=src.map_hashes,
            scripts={rel(p):sha(p) for p in sources},
            outputs=outputs)
        if key=='fig_pipeline_flow':
            manifest[key]['example']=src.workflow_details
        f.write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()

