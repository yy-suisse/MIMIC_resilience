# Waits for the JEPA D2 label training to finish, then embeds, scores and compares its maps (2026-12-07).
#   1. wait until the training log says "done: best validation" (checked every 2 min, gives up after 8 h)
#   2. MIMIC_OUT = out_label: embed_points (c, query, yhat), score.py --center (AUROC, PPV, lift + intervals)
#   3. paired bootstrap: BERT D2 label -> JEPA D2 c; JEPA D2 c -> its query / yhat maps (H 365 and 180)
#   4. MIMIC_OUT = out_code: JEPA D3 code c -> JEPA D2 label c (points and labels are the same in both folders)
# Stops at the first failure. Log: D:\MIMIC\eval_jepa_d2.log
# Usage (PowerShell):
#   cd C:\Users\yy\Desktop\codes_PhD\jepa_mimic\resilience
#   powershell -ExecutionPolicy Bypass -File .\run_eval_jepa_d2.ps1
param([string]$Run = "JEPA_D2_hist_z_label", [int]$MaxWaitHours = 8)
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"                                   # polars tables use box characters: cp1252 cannot write them
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location "C:\Users\yy\Desktop\codes_PhD\jepa_mimic\resilience"
$log = "D:\MIMIC\eval_jepa_d2.log"
$trainLog = "D:\MIMIC\jepa_model\$Run.log"
$runDir = "D:\MIMIC\jepa_model\$Run"

function Note([string]$text) { "=== $(Get-Date -Format s)  $text" | Tee-Object -FilePath $log -Append }
function Step([string]$name, [string[]]$a) {
    Note "$env:MIMIC_OUT  python $name $($a -join ' ')"
    python $name @a 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Note "failed: $name (exit $LASTEXITCODE)"; exit 1 }
}

# 1) wait for the end of the training
$deadline = (Get-Date).AddHours($MaxWaitHours)
Note "waiting for '$trainLog' to report the end of training"
while (-not (Select-String -Path $trainLog -Pattern "done: best validation" -Quiet)) {
    if ((Get-Date) -gt $deadline) { Note "gave up waiting after $MaxWaitHours h"; exit 1 }
    Start-Sleep -Seconds 120
}
Note "training finished"
Start-Sleep -Seconds 60                                  # let the training process release the GPU

# 2) maps and scores, label folder
$env:MIMIC_OUT = "D:\MIMIC\out_label"
Step "embed_points.py" @("--run", $runDir)
Step "score.py" @("--embedding", $Run, "--center")

# 3) paired bootstrap, label folder
Step "paired_bootstrap.py" @("--a", "BERT_D2/c_ctr", "--b", "$Run/c_ctr", "--n-boot", "2000")
foreach ($m in "query_g0_h365_ctr", "yhat_g0_h365_ctr", "query_g0_h180_ctr", "yhat_g0_h180_ctr") {
    Step "paired_bootstrap.py" @("--a", "$Run/c_ctr", "--b", "$Run/$m", "--n-boot", "2000")
}

# 4) JEPA D3 code vs JEPA D2 label
$env:MIMIC_OUT = "D:\MIMIC\out_code"
Step "paired_bootstrap.py" @("--a", "JEPA_D3_hist_z_code/c_ctr", "--b", "D:\MIMIC\out_label\resilience\scores\$Run\c_ctr", "--n-boot", "2000")
Note "all done: D:\MIMIC\out_label\resilience\scores\$Run, D:\MIMIC\out_label\resilience\scores\paired, D:\MIMIC\out_code\resilience\scores\paired"
