# ATU Kampus x3 dunyasini Minecraft (Java) kayit klasorune kopyalar.
param([string]$Name = 'ATU Kampus x3')
$ErrorActionPreference = 'Stop'
$src = Join-Path $PSScriptRoot $Name
$saves = Join-Path $env:APPDATA '.minecraft\saves'
$dst = Join-Path $saves $Name
if (-not (Test-Path (Join-Path $src 'level.dat'))) { throw "Dunya bulunamadi: $src" }
New-Item -ItemType Directory -Force $saves | Out-Null
if (Test-Path $dst) {
    $bak = "$dst.yedek-" + (Get-Date -Format 'yyyyMMdd-HHmmss')
    Move-Item $dst $bak
    Write-Host "Eski kopya yedeklendi: $bak"
}
Copy-Item $src $dst -Recurse
Remove-Item (Join-Path $dst 'onizleme.png') -ErrorAction SilentlyContinue
$n = (Get-ChildItem (Join-Path $dst 'region') -Filter *.mca).Count
Write-Host "Tamam: $dst ($n region dosyasi)"
