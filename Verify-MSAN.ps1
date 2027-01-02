[CmdletBinding()]
param([string]$Python='python',[switch]$Monitoring,[switch]$Benchmark)
$ErrorActionPreference='Stop'
$oldPath=$env:PYTHONPATH
$oldSite=$env:PYTHONNOUSERSITE
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONPATH=Join-Path $PSScriptRoot 'src'
    $env:PYTHONNOUSERSITE='1'
    $Version = & $Python -B -c "import tomllib,pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'])"
    if ($LASTEXITCODE -ne 0 -or $Version -ne '0.2.0rc4') {throw 'Unexpected review version'}
    & $Python -B -c "import pathlib,msan_research; p=pathlib.Path(msan_research.__file__).resolve(); print(p); sys_exit=0 if p==pathlib.Path('src/msan_research/__init__.py').resolve() else 1; raise SystemExit(sys_exit)"
    if ($LASTEXITCODE -ne 0) {throw 'Wrong source import'}
    $InstalledVersion = & $Python -B -m msan_research --version
    if ($LASTEXITCODE -ne 0 -or $InstalledVersion -ne $Version) { throw "Build or install the matching wheel before testing" }
    $Modules=@('test_package','test_reports','test_grouped','test_exact_candidate')
    if ($Monitoring) { $Modules+='test_monitoring' }
    & $Python -B -m unittest -v @Modules
    if ($LASTEXITCODE -ne 0) {throw 'Tests failed'}
    & $Python -B -m msan_research demo
    if ($LASTEXITCODE -ne 0) {throw 'Demo failed'}
    if ($Benchmark) {
        & $Python -B benchmark.py
        if ($LASTEXITCODE -ne 0) {throw 'Reference benchmark failed'}
    }
    Write-Host '[PASS] Staged source checks completed. No publication.'
} finally {
    Pop-Location
    $env:PYTHONPATH=$oldPath
    $env:PYTHONNOUSERSITE=$oldSite
}
