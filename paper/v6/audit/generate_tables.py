#!/usr/bin/env python3
"""Regenerate v6 numerical tables and data from registered experiment outputs."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from cv_blocked import _core
from paper_v6_data import REGISTRY, NAMES, MODELS, Sources, rel, sha

ap = argparse.ArgumentParser()
ap.add_argument('--registry',type=Path,default=REGISTRY)
ap.add_argument('--out',type=Path,default=PAPER)
args=ap.parse_args()
PAPER=args.out
for folder in ['audit','tables','source_data']:
    (PAPER/folder).mkdir(parents=True,exist_ok=True)
DATA=PAPER/'source_data'
src=Sources(args.registry)
load=src.read
REGIONS={r:(name,src.reg['projects'][r]) for r,name in NAMES.items()}
outputs=[]


def data(name,x):
    dest=DATA/(name+'.csv')
    pd.DataFrame(x).to_csv(dest,index=False)
    outputs.append(dest)


def csvout(name, rows):
    outputs.append(DATA / (name + '.csv'))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (DATA / (name + '.csv')).open('w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def table(name, label, caption, header, rows, size='small', pad=3.3):
    outputs.append(PAPER / 'tables' / (name+'.tex'))
    # Explicit line breaks in headings avoid unreadable downscaling.
    header = [r'\shortstack{' + h + '}' if r'\\' in h else h for h in header]
    align = 'll' + 'r' * (len(header) - 2)
    text = [r'\begin{table}[htbp]', '\\centering\\' + size,
            r'\setlength{\tabcolsep}{'+str(pad)+'pt}', r'\caption{' + caption + '}',
            r'\label{' + label + '}', r'\begin{tabular}{' + align + '}',
            r'\toprule', ' & '.join(header) + r' \\', r'\midrule']
    last = None
    for row in rows:
        row = list(map(str, row))
        if row[0] != last and last is not None:
            text.append(r'\addlinespace')
        last, row[0] = row[0], row[0] if row[0] != last else ''
        text.append(' & '.join(row) + r' \\')
    text += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    (PAPER / 'tables' / (name + '.tex')).write_text('\n'.join(text))


def main():
    phi = load('projects/cv_phi_check.json')
    rows, full = [], []
    for key, (region, _) in REGIONS.items():
        for record, values in phi['regions'][key].items():
            for x in values:
                full.append(dict(region=region, record=record, phi=x['phi'],
                                 n_events=x['n_events'], excluded_wet_cell_hours_pct=-x['floor_pct']))
        for x in phi['regions'][key]['full']:
            chosen = 0.1 if key == 'amazon' else 0.02
            ph = f"{x['phi']:.2f}"
            if x['phi'] == chosen:
                ph = r'\textbf{' + ph + '}'
            rows.append([region, ph, x['n_events'], f"{-x['floor_pct']:.1f}"])
    csvout('thresholds', full)
    table('thresholds', 'tab:s-phi',
          'Candidate thresholds on the 24-year primary records. Bold identifies the selected threshold. Excluded denotes the percentage of observed wet cell-hours outside retained event spans.',
          ['Region', r'$\phi$', 'Events', r'Excluded (\%)'], rows)

    sd={f.stem:src.csv(f.stem,src.sd) for f in sorted(src.sd.glob('*.csv'))}
    for key,x in sd.items():
        if key=='x8':
            x['setting']=x.setting.str.replace(' (adopted rule)','',regex=False)
        if key=='tail_sensitivity':
            x=x.copy()
            x.insert(0,'duration_mode',x.variant.map(lambda v:'token' if v=='Hourly resampling' else 'token_daily'))
            x['variant']=x.variant.replace({'Adopted rule':'Whole-day reference'})
        data(key,x.drop(columns=['v5_run'],errors='ignore'))
    for key in ('idf_cells','idf_summary','cv_bands','cv_bands_summary','equal_length_insample',
                'intensity_quantiles_eq','d1_three_terms','d1_summary','dependence','dependence_diff',
                'design_depth_R3','tail_native','arf','corr','novelty','equal_length_insample_summary',
                'tail_native_idf_cells','dependence_folds_amazon','dependence_folds_saudi','dependence_folds_europe'):
        x=src.csv(key)
        if key=='novelty':
            x=x[x.run.isin(['R3','naive'])]
        data(key,x[[c for c in x if not c.endswith('_v5')]])
    for key in ('r7_metrics','r7_offset_weights','r7_source_usage','r7_phase_restored_summary','r7_phase_restored_curves'):
        x=src.csv(key,src.timing)
        if 'run' in x:
            x=x[x.run.isin(['R3','R7'])]
        data(key,x)
    for f in sorted(ROOT.glob(src.results['imerg_qc'])):
        if f.name=='sens_idf_cells.csv':
            continue
        data(f.stem,src.csv(f.stem,f.parent))
    for name in ('design_depth_R3_gevml_diag','intensity_quantiles_eq_checks'):
        target=DATA/(name+'.json')
        target.write_bytes(src.path(src.x7/target.name).read_bytes())
        outputs.append(target)
    diag=src.read(src.x7/'design_depth_R3_gevml_diag.json')
    ids=src.csv('idf_summary').set_index(['region','run'])
    rows=[]
    labels=['Full','No monthly cond.','No joint attributes','No alignment','No transitions','Naive']
    for r,name in NAMES.items():
        for run,label in zip(MODELS,labels):
            m=_core(src.metrics(r,MODELS[run]))
            score='---'
            if run!='R4':
                j=ids.loc[r,run]
                score=f'{round(j.in_band_frac_24yr*30)}/30, {j.median_abs_err_pct_24yr:.1f}'
            rows.append([name,label,f"{m['wet_fraction_pbias_pct']:+.1f}",
                         *[f'{m[k]:.3f}' for k in ('monthly_rmse_rel','diurnal_rmse','event_duration_ks','dry_spell_ks')],
                         f"{m['event_count_sim_per_yr']:.1f}/{m['event_count_obs_per_yr']:.1f}",score])
    table('ablation','tab:s-ablation',r'In-sample comparisons of 100 annual members with IMERG. Wet is relative wet-cell-hour bias (\%). Monthly and diurnal give relative monthly and mean single-member occurrence RMSE. Duration and dry spell give KS distances. Events are simulated/observed annual counts. IDF gives coverage by 24-year intervals and median absolute error (\%). A dash indicates that grid-cell maxima were unavailable.',
          ['Region','Model','Wet','Monthly','Diurnal','Duration',r'Dry\\spell','Events','IDF'],rows,'footnotesize',2.6)
    rows=[]
    for a in sd['parameter_sensitivity'].itertuples():
        rows.append([a.region,a.variant.replace('$k=','$K='),a.n_events,f'{a.wet_fraction_pbias_pct:+.1f}',
                     *[f'{v:.3f}' for v in (a.diurnal_rmse,a.event_duration_ks,a.event_volume_ks,a.dry_spell_ks)]])
    table('sensitivity','tab:s-sensitivity',r'In-sample parameter sensitivity for 100 annual members. Library is the observed event count. Wet and diurnal are as in Table~\ref{tab:s-ablation}. The last three columns give KS distances for event duration, event rainfall and dry-spell length.',
          ['Region','Setting','Library','Wet','Diurnal','Duration','Rainfall','Dry spell'],rows)
    cv=src.csv('cv_bands')
    rows=[]
    for a in sd['cross_validation'].itertuples():
        r=next(k for k,v in NAMES.items() if v==a.region)
        f=int(a.fold[-1])
        b=cv[(cv.region==r)&(cv.scheme=='full')&(cv.fold==f)]
        counts=b.groupby('stat').in_eq.sum()
        rows.append([a.region,f'{1995+6*f}--{2000+6*f}',f'{a.wet_fraction_pbias_pct:+.1f}',
                     *[f'{v:.3f}' for v in (a.diurnal_rmse,a.dry_spell_ks,a.acf_intensity_rmse)],
                     f'{a.event_count_sim_per_yr:.1f}/{a.event_count_obs_per_yr:.1f}',f'{a.areal_max24_ratio:.2f}',
                     f'{counts.monthly}/12','Yes' if counts.wet_fraction else 'No'])
    sums=cv[cv.fold>0].groupby(['scheme','stat'])[['in_eq','in_member']].sum()
    def totals(k,stat):
        return ', '.join(str(sums.loc[m,stat][k]) for m in ['full','notrans','naive'])
    table('cv','tab:s-cv',r'RainForge in each withheld block (100 annual members). Wet, diurnal, dry spell and events follow Table~\ref{tab:s-ablation}. ACF is intensity autocorrelation RMSE. Areal is the simulated/observed mean annual 24-hour areal maximum. The last columns give coverage by six-year intervals. Across 144 monthly means, counts for the full model, no transitions and naive resampling were '+totals('in_eq','monthly')+' with six-year intervals and '+totals('in_member','monthly')+' with single-year intervals, respectively.',
          ['Region','Withheld','Wet','Diurnal',r'Dry\\spell','ACF','Events','Areal',r'Months\\covered',r'Wet\\covered'],rows,'footnotesize',3)
    rows=[]
    for r,name in NAMES.items():
        d=src.csv('d1_summary')
        for setting,title in [('in-sample','Fit'),('cv-mean','CV')]:
            for scheme,label in [('full','Full'),('notrans','No trans.'),('naive','Naive')]:
                a=d[(d.region==r)&(d.setting==setting)&(d.scheme==scheme)].iloc[0]
                rows.append([name,title+', '+label,*[r'\num{'+f'{a[k]:.1e}'+'}' for k in ('bias2','shape','member_var','mean_member_mse','obs_interannual_var')],
                             f'{a.member_var/a.obs_interannual_var:.2f}',f'{a.mean_member_rmse:.3f}',
                             '---' if scheme=='naive' else f'{a.rmse_reduction_vs_naive_pct:.1f}'])
    table('diurnal','tab:s-diurnal',r'Diurnal occurrence errors against the full record (Fit) and four withheld blocks (CV, mean of fold statistics). Squared bias, shape error and member variance sum to mean single-member MSE. Obs. is observed interannual variance. Ratio is member variance divided by Obs. The last columns give mean single-member RMSE and its reduction relative to naive resampling (\%) for 100 members per fit.',
          ['Region','Model',r'Bias$^2$','Shape',r'Member\\variance','MSE','Obs.','Ratio','RMSE','Drop'],rows,'footnotesize',2.3)
    d=src.csv('dependence')
    diff=src.csv('dependence_diff')
    rows=[]
    for r,name in NAMES.items():
        for setting,title,full,no in [('in_sample','Fit','R3','R4'),('out_of_sample','CV','cv_full','cv_notrans')]:
            for k,label in [('rain_spearman','Rainfall'),('duration_spearman','Duration'),('heavy_after_heavy','Heavy')]:
                def subset(x):
                    return x[(x.region==r)&(x.setting==setting)&(x.level=='event')&(x.stat==k)]
                a=subset(d).set_index('run')
                b=subset(diff).iloc[0]
                def fmt(model):
                    v=a.loc[model]
                    return f'{v.value:.3f}'+(r'$^{\ddagger}$' if model!='obs' and not v.obs_in_band_eq else '')
                delta=f'{b["diff"]:+.3f}'
                if b.excludes_zero:
                    delta=r'\textbf{'+delta+'}'
                rows.append([name,title,label,fmt('obs'),fmt(full),fmt(no),delta,f'$[{b.ci_lo:.3f}, {b.ci_hi:.3f}]$'])
    table('dependence','tab:s-dependence',r'Adjacent-event dependence in sample (Fit) and pooled over four withheld blocks (CV). Rainfall and duration give Spearman correlations. Heavy gives the probability of a heavy event following a heavy event. Differences (full minus no transitions) are bold when the 90\% member bootstrap interval excludes zero (100 members per fit). $^{\ddagger}$ marks an observed value outside the corresponding equal-length synthetic interval.',
          ['Region','Set','Statistic','Observed','Full','No trans.','Difference',r'90\% interval'],rows)
    t=src.csv('r7_metrics',src.timing)
    ph=src.csv('r7_phase_restored_summary',src.timing).set_index(['region','curve'])
    alt=src.csv('idf_summary',src.timing).set_index(['region','run'])
    data('phase_idf_summary',alt.reset_index().query("run == 'R7'"))
    rows=[]
    for r,name in NAMES.items():
        for model,title,curve in [('obs','Observed','observed'),('R3','Aligned','R3 actual'),('R7','Phase','R7 actual')]:
            z=t[(t.region==r)&(t.run==('R3' if model=='obs' else model))].set_index('metric')['obs' if model=='obs' else 'value']
            a=ph.loc[r,curve]
            bias='---'
            if model!='obs' and r=='saudi':
                bias=f'{(ids if model=="R3" else alt).loc[r,model].median_signed_err_pct_24yr:+.1f}'
            rows.append([name,title,f'{z.events_per_yr:.1f}',*(['---','---'] if model=='obs' else [str(Decimal(str(z.merges_per_yr)).quantize(Decimal('0.1'),rounding=ROUND_HALF_UP)),f'{z.event_gap_KS:.3f}']),
                         f'{z.event_duration_mean_h:.1f}',f'{a.amp_maxmin:.3f}',f'{a.h1_amp:.3f}',
                         f'{ph.loc[r,"R7 phase-restored"].amp_maxmin:.3f}' if model=='R7' else '---',f'{z.annual_mm:.0f}',bias])
    table('timing','tab:s-timing',r'In-sample timing diagnostics for 100 annual members. Counts and mergers are per year. Gap is the KS distance for inter-event gaps. Range and harmonic denote the peak-to-trough range and first harmonic amplitude of diurnal occurrence. Restored gives the range after re-binning. Rain is annual rainfall. IDF shows the median signed error (\%) for the Saudi comparison. Dashes denote inapplicable or unreported comparisons.',
          ['Region','Timing','Count','Mergers','Gap',r'Mean\\hours','Range','Harmonic','Restored',r'Rain\\(mm)','IDF'],rows,'footnotesize',2.7)
    rows=[]
    for a in src.csv('design_depth_R3').query('return_period_yr==100').itertuples():
        ml=a.fit=='gev_ml'
        region_key=next(k for k,v in NAMES.items() if v==a.region)
        flag=ml and diag[region_key]['obs']['rl100_boot_p975'] > 10*a.obs
        synth=ml and diag[region_key]['sim_R3']['irregular_point_fit_xi_lt_minus1']
        high=r'$\dagger$' if flag else f'{a.obs_hi:.1f}'
        rows.append([a.region,{'gumbel':'Gumbel','gev_lm':'GEV-LM','gev_ml':'GEV-ML'}[a.fit],f'{a.obs_shape:.2f}',
                     f'{a.agree_pct_median:.1f}',r'$\dagger$' if flag else f'{a.ci_ratio_median:.1f}',
                     f'{a.obs:.1f} [{a.obs_lo:.1f}, {high}]',
                     f'{a.sim:.1f} [{a.sim_lo:.1f}, {a.sim_hi:.1f}]'+(r'\S' if synth else '')])
    table('design_distributions','tab:s-design',r'Annual design depths from 24 observed years and 100 simulated years. Shape refers to observations. Error is the median absolute difference (\%) for $T\le24$ years. Ratio is the median observed/simulated 95\% bootstrap interval width ratio over all periods. Depths are 100-year estimates [95\% intervals] in mm. $\dagger$ marks unstable ML upper bounds and ratios ($\xi>1$ in ' + f"{diag['amazon']['obs']['share_xi_gt_1_pct']:.1f}" + r'\% of Amazon and ' + f"{diag['saudi']['obs']['share_xi_gt_1_pct']:.1f}" + r'\% of Saudi resamples). \S\ marks the irregular synthetic Amazon fit ($\hat\xi=' + f"{diag['amazon']['sim_R3']['xi_point']:.2f}" + r'$).',
          ['Region','Fit','Shape','Error','Ratio','Observed depth','Synthetic depth'],rows,'footnotesize')

    evt = src.evt()
    full, rows = [], []
    for key, (region, _) in REGIONS.items():
        for T in ['100', '1000']:
            z = evt[key]['return_levels'][T]
            s = evt[key]['field_synthesis'][T]['summary']
            factors = s['scale_factor']
            full.append(dict(region=region, nominal_return_period_yr=T, pot=z['pot'], lo=z['ci90'][0], hi=z['ci90'][1],
                             n_distinct=s['n_distinct_sources'], n_pool_after_fallback=s["n_eligible"],
                             fallback=s['fallback_largest'], factor_min=factors['min'], factor_max=factors['max'],
                             n_peak_cell_over_record=s['n_peak_cell_over_record'], n_templates=s['n_templates']))
            rows.append([region, T, f"{z['pot']:.1f} [{z['ci90'][0]:.1f}, {z['ci90'][1]:.1f}]",
                         s['n_distinct_sources'], 'Yes' if s['fallback_largest'] else 'No',
                         f"{factors['min']:.2f}--{factors['max']:.2f}", s['n_peak_cell_over_record']])
    csvout('design_templates', full)
    # Preserve full parameter/threshold sensitivity without repeated prose or another printed table.
    (DATA / 'areal_tail_fit.json').write_text(json.dumps({k: {f:v for f,v in d.items() if f not in ['field_synthesis','transposition']} for k,d in evt.items()}, indent=2)+'\n')
    table('design_templates', 'tab:s-pot',
          r'Conditional design storms. Depth is the imposed POT estimate [90\% interval] in mm. Sources gives the number of distinct storms among 20 templates. Fallback uses the largest three storms. Factor is the realized final scaling range. Peaks gives the number of templates exceeding the observed maximum hourly cell intensity.',
          ['Region', r'$T$ (yr)', 'Depth (mm)', 'Sources', 'Fallback', 'Factor', 'Peaks'], rows)

    outputs.append(DATA/'areal_tail_fit.json')
    tails=src.tails()
    data('tail_mapping',tails)
    # Per-token totals can double-count overlaps. Replay last-write ownership
    # and count each hour of the archived domain series exactly once.
    contribution=[]
    for r,name in NAMES.items():
        folder=src.run(r,'upper_tail_native_final')/'members'
        tokens=pd.read_parquet(src.path(folder/'tokens.parquet'))
        dm=np.load(src.path(folder/'hourly.npz'))['dm'].astype(float)
        mask=np.zeros_like(dm,dtype=bool)
        for token in tokens.itertuples():
            span=slice(token.start_idx,token.start_idx+token.hours_written)
            mask[token.member,span]=token.inst_tail
        contribution.append(dict(region=name,token_pct=100*tokens.inst_tail.mean(),
            written_event_hour_pct=100*tokens.hours_written[tokens.inst_tail].sum()/tokens.hours_written.sum(),
            final_rainfall_pct=100*dm[mask].sum()/dm.sum()))
    data('native_contribution',contribution)
    rows=[]
    for _,a in tails.iterrows():
        rows.append([a.region,a.label,int(a.distinct),f'{a.effective:.1f}',f'{a.self_match_pct:.1f}',f'{a.moved_pct:.1f}',
                     f'{a.idf_in_band}/30',f'{a.idf_median_signed_pct:+.1f}',f'{a["48h"]:+.1f}'.replace("-0.0","0.0"),f'{a.share_48eq2x24_pct:.2f}',
                     f'{a.wet_fraction_pbias_pct:+.1f}',f'{a.variogram_rmse:.3f}',f'{a.diurnal_rmse:.3f}'])
    table('tail','tab:s-tail',r'Upper-tail experiments (100 members in sample). Sources and Eff. are distinct and effective source counts. Self and moved are percentages of large tokens. Cover is IDF coverage by 24-year intervals. Bias and 48\,h are median signed IDF errors (\%) overall and at 48 hours. Twice gives the percentage of grid-cell years with a 48/24-hour maximum ratio within 0.01 of two. Wet is relative bias (\%). The last columns give variogram and mean single-member diurnal RMSE.',
          ['Region','Mapping','Sources','Eff.','Self','Moved','Cover','Bias','48 h','Twice','Wet','Vario.','Diurn.'],rows,'footnotesize',2.0)
    rows=[]
    for a in sd['domain_extent'].itertuples():
        rows.append([a.region,a.side_deg,f'{a.phi:.2f}',a.n_events,f'{a.wet_fraction_pbias_pct:+.1f}',f'{a.dry_spell_ks:.3f}',f'{a.diurnal_rmse:.3f}',f'{round(.30*a.idf_coverage)}/30',f'{a.idf_error:.1f}'])
    table('domain','tab:s-domain',r'Nested domains for 2001--2024 (100 annual members). Side is the angular domain width. Wet, dry spell and diurnal follow Table~\ref{tab:s-ablation}. IDF columns give the count within 24-year synthetic intervals and median absolute error (\%).',
          ['Region',r'Side ($^\circ$)',r'$\phi$','Events','Wet','Dry spell','Diurnal','IDF cover','IDF error'],rows)
    manifest=dict(inputs=src.manifest(),scripts={rel(p):sha(p) for p in (Path(__file__).resolve(),ROOT/'scripts/paper_v6_data.py',ROOT/'scripts/cv_blocked.py')},
                  outputs={str(p.relative_to(PAPER)):sha(p) for p in outputs})
    (PAPER/'audit/table_sources.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    main()
