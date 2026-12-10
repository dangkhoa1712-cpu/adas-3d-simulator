$ErrorActionPreference = 'Stop'
$piTarget = Read-Host 'Tai khoan va IP/hostname Pi (vi du phuong@192.168.1.3)'
if ($piTarget -notmatch '^[A-Za-z_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*$') {
    throw 'Nhap dang user@IP hoac user@hostname; khong them lenh SSH.'
}
Get-Command ssh, scp -ErrorAction Stop | Out-Null
$archive = Join-Path $PSScriptRoot 'ADAS_MODEL_B1.tar.gz'
$checksum = (Get-Content -LiteralPath (Join-Path $PSScriptRoot 'ARCHIVE_SHA256.txt') -Raw).Trim()
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $checksum) {
    throw 'Goi nen khong khop SHA256.'
}
$remoteArchive = 'ADAS_MODEL_B1_' + [guid]::NewGuid().ToString('N') + '.tar.gz'
& scp $archive "${piTarget}:~/$remoteArchive"
if ($LASTEXITCODE -ne 0) { throw 'Chep goi that bai.' }
$remote = @'
set -eu
mkdir -p "$HOME/adas_models"
dest=$(mktemp -d "$HOME/adas_models/B1_20261208_XXXXXX")
tar -xzf "$HOME/__ARCHIVE__" -C "$dest"
cd "$dest"
echo "MODEL DIRECTORY: $dest"
bash KIEM_TRA.sh
echo "READY: $dest"
echo 'Model da chep va kiem tra; chua thay backend cua run.py.'
'@
$remote = $remote.Replace('__ARCHIVE__', $remoteArchive).Replace("`r", '')
& ssh $piTarget $remote
if ($LASTEXITCODE -ne 0) {
    throw 'Kiem tra Pi chua dat. Xem loi phia tren; model dang van hanh khong bi thay doi.'
}
