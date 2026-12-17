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

if (-not (Test-Path "README.md") -or -not (Test-Path "LICENSE") -or -not (Test-Path "pyproject.toml") -or -not (Test-Path "VERSION")) {
    throw "Run this script from the QALC project root."
}

$version = (Get-Content -Raw "VERSION").Trim()
if ($version -notmatch '^\d+\.\d+\.\d+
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
    Invoke-Git commit -m "Release QALC $version"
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
$tagName = "v$version"
$tagExists = (& git rev-parse -q --verify "refs/tags/$tagName" 2>$null)
if ($LASTEXITCODE -eq 0 -and $tagExists) {
    $tagCommit = (& git rev-list -n 1 $tagName).Trim()
    $headCommit = (& git rev-parse HEAD).Trim()
    if ($tagCommit -ne $headCommit) {
        throw "Tag $tagName already exists but does not point to HEAD; refusing to move it."
    }
} else {
    Invoke-Git tag -a $tagName -m "QALC $version"
}
Invoke-Git push origin $tagName

Write-Host "Published main and tag $tagName to $RemoteUrl"
) {
    throw "VERSION must contain a semantic X.Y.Z version."
}
$versionLine = Select-String -Path "pyproject.toml" -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1
if (-not $versionLine -or $versionLine.Matches[0].Groups[1].Value -ne $version) {
    throw "VERSION and pyproject.toml project.version do not match."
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
    Invoke-Git commit -m "Release QALC $version"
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
$tagExists = (& git rev-parse -q --verify "refs/tags/v$version" 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $tagExists) {
    Invoke-Git tag -a v$version -m "QALC $version"
}
Invoke-Git push origin v$version

Write-Host "Published main and tag v$version to $RemoteUrl"
