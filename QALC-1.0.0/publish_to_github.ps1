[CmdletBinding()]
param(
    [string]$RemoteUrl = "https://github.com/AgentZarif/QALC.git"
)

$ErrorActionPreference = "Stop"

function Invoke-Git {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$GitArgs)
    & git @GitArgs
    if ($LASTEXITCODE -ne 0) {
        throw "git $($GitArgs -join ' ') failed with exit code $LASTEXITCODE"
    }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is not installed or is not on PATH. Install Git, then rerun this script."
}

if (-not (Test-Path "README.md") -or -not (Test-Path "LICENSE") -or -not (Test-Path "pyproject.toml")) {
    throw "Run this script from the extracted QALC-1.0.0 project root."
}

$authorName = (& git config --get user.name 2>$null)
$authorEmail = (& git config --get user.email 2>$null)
if (-not $authorName -or -not $authorEmail) {
    throw "Configure your Git author identity first: git config --global user.name 'Your Name' and git config --global user.email 'you@example.com'."
}

if (-not (Test-Path ".git")) {
    Invoke-Git init --initial-branch=main
} else {
    Invoke-Git rev-parse --is-inside-work-tree | Out-Null
    Invoke-Git branch -M main
}

Invoke-Git add --all
$staged = (& git diff --cached --quiet; $LASTEXITCODE)
if ($staged -eq 0) {
    Write-Host "No staged changes. The existing local repository is already clean."
} else {
    Invoke-Git commit -m "Release QALC 1.0.0"
}

$existingRemote = (& git remote get-url origin 2>$null)
if ($LASTEXITCODE -eq 0 -and $existingRemote) {
    if ($existingRemote.TrimEnd('/') -ne $RemoteUrl.TrimEnd('/')) {
        throw "An origin remote already exists ($existingRemote). Refusing to replace it automatically."
    }
} else {
    Invoke-Git remote add origin $RemoteUrl
}

Invoke-Git push --set-upstream origin main
$tagExists = (& git rev-parse -q --verify "refs/tags/v1.0.0" 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $tagExists) {
    Invoke-Git tag -a v1.0.0 -m "QALC 1.0.0"
}
Invoke-Git push origin v1.0.0

Write-Host "Published main and tag v1.0.0 to $RemoteUrl"
