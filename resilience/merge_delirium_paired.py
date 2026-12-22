"""Join the delirium paired tests (scores/paired_del/, run_delirium_paired.sh) to the 10-disease paired files
(scores/paired/), redo Holm over the diseases of each (comparison, split, horizon, metric) from the raw p, and
write the dashboard's allp table (AUROC and PPV top 5 %), plus the list of tests whose significance changes.

A comparison is named "<A> c → <B> map" as on the dashboard; c vs query / yhat files of one horizon are joined
(the query or yhat of horizon H is kept at H only). Comparisons without a delirium run keep their 10 diseases.

Usage:  python merge_delirium_paired.py --out <folder for allp_2026-12-22.csv and flips.csv>
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from paired_bootstrap import holm

ROOT = {'code': Path(r'D:\MIMIC\out_code\resilience\scores'), 'label': Path(r'D:\MIMIC\out_label\resilience\scores')}
NAME = {('code', 'BERT_D2'): 'BERT D2 code', ('code', 'BERT_D3'): 'BERT D3 code', ('code', 'JEPA_D3_hist_z_60k_code'): 'hist_z-60k D3 code',
        ('code', 'JEPA_D3_hist_z_tg_code'): 'TG D3 code', ('code', 'JEPA_D3_hist_z_cs_code'): 'CS D3 code', ('code', 'JEPA_D3_hist_z_code'): 'hist_z D3 code',
        ('label', 'BERT_D2'): 'BERT D2 label', ('label', 'BERT_D3'): 'BERT D3 label', ('label', 'JEPA_D2_hist_z_60k_label'): 'hist_z-60k D2 label',
        ('label', 'JEPA_D2_hist_z_tg_label'): 'TG D2 label', ('label', 'JEPA_D2_hist_z_label'): 'hist_z D2 label'}


def side(env, tag):
    """(dashboard map name, horizon of a query / yhat map or None) of one side of a file name."""
    m = re.match(r'(?:out_(code|label)-)?([A-Za-z0-9_]+?)-(c_ctr|(query|yhat)_g0_h(\d+)_ctr)$', tag)
    key, emb, mp, kind, h = m.groups()
    return f"{NAME[(key or env, emb)]} {kind or 'c'}", int(h) if h else None


def load(folder, env):
    out = []
    for f in sorted((ROOT[env] / folder).glob('*__vs__*.csv')):
        ta, tb = f.stem.split('__vs__')
        (a, ha), (b, hb) = side(env, ta), side(env, tb)
        d = pd.read_csv(f)
        d = d[d.metric.isin(['auroc', 'ppv_5'])]
        h = ha or hb
        if h:
            d = d[d.horizon == h]
        out.append(d.assign(comp=f'{a} → {b}'))
    return pd.concat(out) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    old = pd.concat([load('paired', e) for e in ROOT])
    old = old[old.disease != 'delirium']
    new = pd.concat([load('paired_del', e) for e in ROOT])
    allp = pd.concat([old, new], ignore_index=True)
    keys = ['comp', 'split', 'horizon', 'metric']
    allp['p_holm_10'] = allp['p_holm']
    allp['p_holm'] = allp.groupby(keys)['p'].transform(lambda p: pd.Series(holm(p.to_numpy()), index=p.index))
    cols = ['comp', 'disease', 'horizon', 'split', 'metric', 'a', 'b', 'delta', 'delta_lo', 'delta_hi', 'p', 'p_holm']
    out = Path(args.out)
    allp.sort_values(keys + ['disease'])[cols].to_csv(out / 'allp_2026-12-22.csv', index=False)
    t = allp[allp.disease != 'delirium']
    flips = t[(t.p_holm_10 < 0.05) != (t.p_holm < 0.05)]
    flips[cols + ['p_holm_10']].to_csv(out / 'flips_2026-12-22.csv', index=False)
    print(f'{allp.comp.nunique()} comparisons, {len(allp)} rows; delirium rows {int((allp.disease == "delirium").sum())}; flips {len(flips)}')
    print(flips[['comp', 'disease', 'horizon', 'split', 'metric', 'delta', 'p_holm_10', 'p_holm']].to_string())


if __name__ == '__main__':
    main()
