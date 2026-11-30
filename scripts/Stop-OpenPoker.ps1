[CmdletBinding()]
param([Parameter(Mandatory)][string]$Manifest)
$ErrorActionPreference = 'Stop'
$run = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
$logPath = Join-Path $run.run_directory 'session.jsonl'
# Match the exact run log argument, as well as the Python module, before stopping anything.
$owned = @(Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match '(?i)python(?:\.exe)?"?\s+"?-u"?\s+"?-m"?\s+"?scripts\.openpoker_client"?(?:\s|$)' -and
    $_.CommandLine.Contains($logPath)
})
foreach ($process in $owned) {
    Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue
    Write-Output ('Stopped OpenPoker PID ' + $process.ProcessId)
}
if (-not $owned.Count) { Write-Output 'No matching OpenPoker processes are running.' }
