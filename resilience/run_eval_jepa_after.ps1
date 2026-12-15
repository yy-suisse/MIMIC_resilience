# Waits for a JEPA training to end, then embeds, scores and compares its maps (2026-12-09).
#   1. wait while a python process with "--run-name <Run>" is running (checked every 2 min, gives up after 12 h)
#   2. check that last.pt reached its max_steps (a crashed run is not evaluated)
#   3. MIMIC_OUT = out_<Key>: embed_points (c, query, yhat), score.py --center (AUROC, PPV, lift + intervals)
#   4. paired bootstrap (2,000 draws): each baseline map -> <Run>/c_ctr, then <Run>/c_ctr -> its query / yhat maps
# Stops at the first failure. Log: D:\MIMIC\eval_<Run>.log
# Usage (PowerShell), from the resilience folder:
#   powershell -ExecutionPolicy Bypass -File .\run_eval_jepa_after.ps1 -Run JEPA_D3_hist_z_tg_code -Key code
#   powershell -ExecutionPolicy Bypass -File .\run_eval_jepa_after.ps1 -Run JEPA_D2_hist_z_cs_label -Key label -Baselines BERT_D2/c_ctr,JEPA_D2_hist_z_label/c_ctr
# A baseline of the other token key is given as an absolute map folder (D:\MIMIC\out_label\resilience\scores\<emb>\<map>).
param([Parameter(Mandatory = $true)][string]$Run,
      [ValidateSet("code", "label")][string]$Key = "code",
      [string[]]$Baselines = @("BERT_D3/c_ctr", "JEPA_D3_hist_z_code/c_ctr", "JEPA_D3_hist_z_cs_code/c_ctr"),
      [int]$MaxWaitHours = 12)
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONUTF8 = "1"                                   # polars tables use box characters: cp1252 cannot write them
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Set-Location "C:\Users\yy\Desktop\codes_PhD\jepa_mimic\resilience"
$log = "D:\MIMIC\eval_$Run.log"
$runDir = "D:\MIMIC\jepa_model\$Run"

function Note([string]$text) { "=== $(Get-Date -Format s)  $text" | Tee-Object -FilePath $log -Append }
function Step([string]$name, [string[]]$a) {
    Note "$env:MIMIC_OUT  python $name $($a -join ' ')"
    python $name @a 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { Note "failed: $name (exit $LASTEXITCODE)"; exit 1 }
}
function Get-Training { Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*train_jepa*--run-name $Run*" } }

# 1) wait for the end of the training
$deadline = (Get-Date).AddHours($MaxWaitHours)
Note "waiting for the training of $Run to end"
while (Get-Training) {
    if ((Get-Date) -gt $deadline) { Note "gave up waiting after $MaxWaitHours h"; exit 1 }
    Start-Sleep -Seconds 120
}
Note "training process ended"
Start-Sleep -Seconds 60                                  # let the GPU be released

# 2) only a finished run is evaluated
python -c "import torch, sys; ck = torch.load(r'$runDir\last.pt', map_location='cpu', weights_only=False); s, m = ck['step'], ck['config']['args']['max_steps']; print(f'last.pt at step {s} of {m}'); sys.exit(0 if s >= m else 3)" 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Note "the run did not reach max_steps: not evaluated"; exit 1 }

# 3) maps and scores
$env:MIMIC_OUT = "D:\MIMIC\out_$Key"
Step "embed_points.py" @("--run", $runDir)
Step "score.py" @("--embedding", $Run, "--center")

# 4) paired bootstrap
foreach ($b in $Baselines) {
    Step "paired_bootstrap.py" @("--a", $b, "--b", "$Run/c_ctr", "--n-boot", "2000")
}
foreach ($m in "query_g0_h365_ctr", "yhat_g0_h365_ctr", "query_g0_h180_ctr", "yhat_g0_h180_ctr") {
    Step "paired_bootstrap.py" @("--a", "$Run/c_ctr", "--b", "$Run/$m", "--n-boot", "2000")
}
Note "all done: D:\MIMIC\out_$Key\resilience\scores\$Run and D:\MIMIC\out_$Key\resilience\scores\paired"
