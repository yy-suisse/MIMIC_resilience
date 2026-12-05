# Evaluation of the BERT maps, code and label tokenizations (2026-12-04).
# Per key: points, labels, maps (BERT D2, D3 and the baselines), scores plain and centred, map overlaps, risk order.
# Then both keys side by side (compare_keys.py). Stops at the first failure. Log: D:\MIMIC\eval_bert.log
# Usage (PowerShell):
#   cd C:\Users\yy\Desktop\codes_PhD\jepa_mimic\resilience
#   powershell -ExecutionPolicy Bypass -File .\run_eval_bert.ps1
#   powershell -ExecutionPolicy Bypass -File .\run_eval_bert.ps1 -Keys label      # one key only
param([string[]]$Keys = @("code", "label"))
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"                                   # polars tables use box characters: cp1252 cannot write them
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8  # so PowerShell reads Python's UTF-8 output correctly
Set-Location "C:\Users\yy\Desktop\codes_PhD\jepa_mimic\resilience"
$log = "D:\MIMIC\eval_bert.log"
$maps = @("BERT_D2", "BERT_D3", "bag", "demo", "random")
$pairs = @("BERT_D3/c:BERT_D3/c_ctr", "BERT_D2/c_ctr:BERT_D3/c_ctr", "BERT_D3/c_ctr:bag/bag_ctr",
           "BERT_D2/c_ctr:bag/bag_ctr", "BERT_D3/c_ctr:random/random_ctr")

function Step([string]$name, [string[]]$a) {
    "=== $(Get-Date -Format s)  $env:MIMIC_OUT  python $name $($a -join ' ')" | Tee-Object -FilePath $log -Append
    python $name @a 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { "=== failed: $name (exit $LASTEXITCODE)" | Tee-Object -FilePath $log -Append; exit 1 }
}

foreach ($key in $Keys) {
    $env:MIMIC_OUT = "D:\MIMIC\out_$key"          # one folder per token key: arrays, points, labels, maps, scores
    Step "build_points.py" @()
    Step "build_labels.py" @()
    Step "embed_points.py" @("--bert-run", "D:\MIMIC\bert_model\D2_min50_$key")    # builds the D2 arrays first time
    Step "embed_points.py" @("--bert-run", "D:\MIMIC\bert_model\D3_min50_$key")
    Step "embed_points.py" @("--baseline", "bag")                                  # builds the D1 arrays first time
    Step "embed_points.py" @("--baseline", "demo")
    Step "embed_points.py" @("--baseline", "random")
    Step "score.py" (@("--embedding") + $maps)                                     # plain cosine
    Step "score.py" (@("--embedding") + $maps + @("--center"))                     # centred: *_ctr
    Step "compare_maps.py" (@("--pairs") + $pairs)
    Step "order_check.py" (@("--embedding") + $maps)                               # always centred
}
Step "compare_keys.py" @()
Step "compare_keys.py" @("--horizon", "180", "--out", "D:\MIMIC\compare_keys_h180.csv")
"=== $(Get-Date -Format s)  done: D:\MIMIC\compare_keys.csv, D:\MIMIC\compare_keys_h180.csv" | Tee-Object -FilePath $log -Append
