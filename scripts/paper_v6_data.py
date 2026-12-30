"""Resolve registered runs and record the inputs actually read for each display."""
from pathlib import Path
import json
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper/v6'
REGISTRY = ROOT / 'audit/revision/v6_plan/v6_run_registry.json'
NAMES = dict(amazon="Amazon", saudi="Saudi Arabia", europe="Europe")
MODES = dict(baseline="Default", native="Native", daily="Whole-day", hourly="Hourly")
TAILS = dict(baseline="default_R3", native="upper_tail_native_final",
             daily="upper_tail_daily_sensitivity", hourly="upper_tail_hourly_sensitivity")
MODELS = dict(R3="default_R3", abl_nomonth="ablation_no_monthly",
              abl_nocouple="ablation_no_joint_attributes", abl_nosnap="ablation_no_onset_alignment",
              R4="no_type_transitions_R4", naive="naive_resampling",
              markov="markov_benchmark", nsrp="nsrp_benchmark")


def sha(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT))


class Sources:
    def __init__(self, registry=REGISTRY):
        self.paths = {Path(registry).resolve()}
        self.reg = json.loads(Path(registry).read_text())
        self.results = self.reg['results']
        self.x7 = (ROOT / self.results['idf'].split(',')[0]).parent
        self.timing = (ROOT / self.results['timing_R3_vs_R7'].split('*')[0])
        self.sd = ROOT / self.results['table_source_data'].split('*')[0]

    def path(self, p):
        p = ROOT / p
        assert p.is_file(), p
        self.paths.add(p)
        return p

    def read(self, p):
        return json.loads(self.path(p).read_text())

    def csv(self, name, folder=None):
        return pd.read_csv(self.path((folder or self.x7) / (name + '.csv')), float_precision='round_trip')

    def run(self, r, key, fold=None):
        path = self.reg['regions'][r][key]
        if isinstance(path, dict):
            path = path['metrics']
        if fold is not None:
            path = path[fold-1]
        return ROOT / path

    def project(self, r):
        return ROOT / 'projects' / self.reg['projects'][r]

    def metrics(self, r, key, fold=None):
        m = self.read(self.run(r, key, fold) / 'ensemble_metrics.json')
        assert m['n_members'] == 100
        return m

    def evt(self):
        return self.read(self.results['conditional_design_storms'].split()[0])

    def tails(self):
        x = self.csv('tail_native')
        out = []
        for r, name in NAMES.items():
            for mode, label in MODES.items():
                row = x[(x.region == name) & (x.mapping == mode)].iloc[0].to_dict()
                m = self.metrics(r, TAILS[mode])
                s = m['instantiation']['sources']['large']
                out.append(dict(**row, label=label, distinct=s['n_distinct_selected'],
                                effective=s['n_eff_selected']))
        return pd.DataFrame(out).merge(self.csv('tail_native_idf_by_duration'), on=['region','mapping'])

    def manifest(self):
        return {rel(p):sha(p) for p in sorted(self.paths)}

