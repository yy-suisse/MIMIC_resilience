#!/usr/bin/env bash
# Delirium in the paired tests (2026-12-22): score delirium on the query / yhat maps of the JEPAs shown in tab 2,
# then run paired_bootstrap.py for delirium only on every comparison of the dashboard (2,000 draws), into
# scores/paired_del/. merge_delirium_paired.py then joins them to the 10-disease files and redoes Holm over 11.
set -e
cd "$(dirname "$0")"
L='D:\MIMIC\out_label'; C='D:\MIMIC\out_code'
LS='D:\MIMIC\out_label\resilience\scores'; CS='D:\MIMIC\out_code\resilience\scores'
QY="query_g0_h180_ctr query_g0_h365_ctr yhat_g0_h180_ctr yhat_g0_h365_ctr"

MIMIC_OUT=$L python -u add_disease.py --skip-labels --diseases delirium --embedding $(for m in $QY; do printf "JEPA_D2_hist_z_tg_label:%s " $m; done)
MIMIC_OUT=$C python -u add_disease.py --skip-labels --diseases delirium --embedding $(for e in JEPA_D3_hist_z_tg_code JEPA_D3_hist_z_cs_code; do for m in $QY; do printf "%s:%s " $e $m; done; done)

P() { MIMIC_OUT=$1 python -u paired_bootstrap.py --a "$2" --b "$3" --diseases delirium --n-boot 2000 --out-folder paired_del | tail -1; }
# label key
P $L BERT_D2/c_ctr JEPA_D2_hist_z_tg_label/c_ctr
P $L BERT_D2/c_ctr JEPA_D2_hist_z_60k_label/c_ctr
P $L BERT_D2/c_ctr BERT_D3/c_ctr
P $L JEPA_D2_hist_z_60k_label/c_ctr JEPA_D2_hist_z_tg_label/c_ctr
P $L "$CS\\JEPA_D3_hist_z_tg_code\\c_ctr" JEPA_D2_hist_z_tg_label/c_ctr
for m in $QY; do P $L JEPA_D2_hist_z_tg_label/c_ctr JEPA_D2_hist_z_tg_label/$m; done
# code key
P $C BERT_D2/c_ctr BERT_D3/c_ctr
P $C BERT_D2/c_ctr "$LS\\BERT_D2\\c_ctr"
P $C BERT_D3/c_ctr "$LS\\BERT_D2\\c_ctr"
P $C BERT_D3/c_ctr "$LS\\BERT_D3\\c_ctr"
P $C BERT_D3/c_ctr JEPA_D3_hist_z_cs_code/c_ctr
P $C BERT_D3/c_ctr JEPA_D3_hist_z_tg_code/c_ctr
P $C BERT_D3/c_ctr JEPA_D3_hist_z_60k_code/c_ctr
P $C JEPA_D3_hist_z_cs_code/c_ctr JEPA_D3_hist_z_tg_code/c_ctr
P $C JEPA_D3_hist_z_60k_code/c_ctr JEPA_D3_hist_z_tg_code/c_ctr
P $C JEPA_D3_hist_z_60k_code/c_ctr "$LS\\JEPA_D2_hist_z_60k_label\\c_ctr"
for e in JEPA_D3_hist_z_tg_code JEPA_D3_hist_z_cs_code; do for m in $QY; do P $C $e/c_ctr $e/$m; done; done
echo ALL DONE
