[CmdletBinding()]
param(
    [ValidateSet('v9', 'v8')][string]$Version = 'v9',
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Checkpoint,
    [Parameter(Mandatory)][string]$OpponentStats,
    [string]$ProfileBook,
    [string]$KeyFile,
    [string]$RunDirectory,
    [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$sourceRoot = Split-Path $PSScriptRoot -Parent
$Python = (Resolve-Path -LiteralPath $Python).Path
$Checkpoint = (Resolve-Path -LiteralPath $Checkpoint).Path
$OpponentStats = (Resolve-Path -LiteralPath $OpponentStats).Path
$table = Join-Path $sourceRoot 'artifacts/large-open/table-train-001.json'
if ($Version -eq 'v9') {
    if (-not $ProfileBook) { throw 'v9 requires a live-name ProfileBook.' }
    $ProfileBook = (Resolve-Path -LiteralPath $ProfileBook).Path
    if (-not (Test-Path -LiteralPath $table)) { throw 'Missing larger-open table.' }
}
if (-not $RunDirectory) {
    $RunDirectory = Join-Path $sourceRoot ('runs/openpoker-' + $Version + '-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
}
$RunDirectory = [IO.Path]::GetFullPath($RunDirectory)
if (Test-Path -LiteralPath (Join-Path $RunDirectory 'manifest.json')) { throw 'Run directory already has a manifest; use a new directory.' }
$arguments = @('-u', '-m', 'scripts.openpoker_client', '--checkpoint', $Checkpoint,
    '--min-visits', '64', '--buy-in', '5000', '--auto-rebuy', '--fallback', 'equity-guarded-v5',
    '--stack-press', '--deep-value', '--no-learned-postflop', '--river-solver',
    '--defend-3bet', '--flop-peel', '--turn-defend', '--fish-exploit',
    '--opponent-stats', $OpponentStats, '--avoid-strong', 'leave', '--strong-bb100', '220',
    '--min-weak', '3', '--max-strong', '1', '--idle-timeout', '300',
    '--log', (Join-Path $RunDirectory 'session.jsonl'), '--trace', (Join-Path $RunDirectory 'trace.jsonl'))
if ($Version -eq 'v9') { $arguments += @('--opponent-ranges', $ProfileBook, '--postflop-guards', '--large-open-table', $table) }
$hashes = @{}
foreach ($path in @($Checkpoint, $ProfileBook, $table) | Where-Object { $_ }) {
    $hashes[$path] = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
}
$releaseFile = Join-Path $sourceRoot 'release.json'
$commit = if (Test-Path -LiteralPath $releaseFile) {
    (Get-Content -LiteralPath $releaseFile -Raw | ConvertFrom-Json).commit
} else { (git -C $sourceRoot rev-parse HEAD) }
$manifest = [ordered]@{ version=$Version; source=$sourceRoot; commit=$commit; python=$Python;
    arguments=$arguments; hashes=$hashes; run_directory=$RunDirectory; created_utc=[DateTime]::UtcNow.ToString('o') }
if ($DryRun) { $manifest | ConvertTo-Json -Depth 6; return }
$launchMutex = [Threading.Mutex]::new($false, 'Local\TriploOpenPokerLaunch')
if (-not $launchMutex.WaitOne(0)) { throw 'Another OpenPoker launch is in progress.' }
$previousKey = $env:OPEN_POKER_API_KEY
try {
    $existing = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match '(?i)python(?:\.exe)?"?\s+"?-u"?\s+"?-m"?\s+"?scripts\.openpoker_client"?(?:\s|$)' })
    if ($existing.Count) { throw ('OpenPoker client already running: ' + ($existing.ProcessId -join ', ')) }
    if ($KeyFile) { $env:OPEN_POKER_API_KEY = (Get-Content -LiteralPath $KeyFile -Raw).Trim() }
    if (-not $env:OPEN_POKER_API_KEY) { throw 'Set OPEN_POKER_API_KEY or provide a private KeyFile.' }
    New-Item -ItemType Directory -Path $RunDirectory -Force | Out-Null
    # Start-Process accepts one Windows command line; quote each argument, including paths with spaces.
    $commandLine = ($arguments | ForEach-Object { '"' + $_.Replace('"', '\"') + '"' }) -join ' '
    $process = Start-Process -FilePath $Python -ArgumentList $commandLine -WorkingDirectory $sourceRoot `
        -WindowStyle Hidden -RedirectStandardOutput (Join-Path $RunDirectory 'stdout.log') `
        -RedirectStandardError (Join-Path $RunDirectory 'stderr.log') -PassThru
    $manifest.launcher_pid = $process.Id
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $RunDirectory 'manifest.json') -Encoding UTF8
    Write-Output ('Started Triplo ' + $Version + ', launcher PID ' + $process.Id + ', logs ' + $RunDirectory)
} finally {
    $env:OPEN_POKER_API_KEY = $previousKey
    $launchMutex.ReleaseMutex()
    $launchMutex.Dispose()
}
