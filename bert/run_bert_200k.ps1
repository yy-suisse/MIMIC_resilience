# Continue (or start) the four BERT runs with one fixed budget: 200k steps, cosine decay to the floor, no early stop.
# Started from VS Code: Terminal > Run Task > "BERT 200k". Log: D:\MIMIC\bert_model\train_200k.log
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
Set-Location "C:\Users\yy\Desktop\codes_PhD\jepa_mimic\bert"
$log = "D:\MIMIC\bert_model\train_200k.log"
$common = @("--dim", "512", "--layers", "6", "--heads", "8", "--batch-size", "16", "--max-steps", "200000",
            "--patience", "1000", "--num-workers", "2",
            "--masking-config", "..\config\masking_configs_event.yaml", "--resume")
foreach ($r in "D3 code", "D3 label", "D2 code", "D2 label") {
    $m, $key = $r.Split(" ")
    $env:MIMIC_OUT = "D:\MIMIC\out_$key"
    "=== $(Get-Date -Format s)  start $r" | Tee-Object -FilePath $log -Append
    python train_bert.py --model $m --run-name "$($m)_min50_$key" @common 2>&1 | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) { "=== failed: $r (exit $LASTEXITCODE)" | Tee-Object -FilePath $log -Append; exit 1 }
}
"=== $(Get-Date -Format s)  all four runs done" | Tee-Object -FilePath $log -Append
