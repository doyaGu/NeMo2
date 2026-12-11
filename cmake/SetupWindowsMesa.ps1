param(
    [Parameter(Mandatory = $true)][ValidateSet('x86', 'x64')][string]$Architecture
)

# Keep software drivers outside the incremental build cache and release tree.
$ErrorActionPreference = 'Stop'
$version = '26.3.1'
$sha256 = '64e84cf13d67dd354640bf443ed0445e6a83afd06a5729f0750b3744d633b3f1'
$file = "mesa3d-$version-release-msvc.7z"
$archive = Join-Path $env:RUNNER_TEMP $file
$directory = Join-Path $env:RUNNER_TEMP "mesa-$version-$Architecture"
Invoke-WebRequest -Uri "https://github.com/pal1000/mesa-dist-win/releases/download/$version/$file" -OutFile $archive
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $sha256) {
    throw 'Mesa archive checksum mismatch'
}
& 7z e -y "-o$directory" $archive "$Architecture/opengl32.dll" "$Architecture/libgallium_wgl.dll"
if ($LASTEXITCODE -ne 0) { throw 'Mesa OpenGL extraction failed' }
$gl = (Resolve-Path (Join-Path $directory 'opengl32.dll')).Path
$directory >> $env:GITHUB_PATH
"SDL_OPENGL_LIBRARY=$gl" >> $env:GITHUB_ENV
'GALLIUM_DRIVER=llvmpipe' >> $env:GITHUB_ENV
