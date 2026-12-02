<#
.SYNOPSIS
Skrip Deploy Pantas Google Cloud Run untuk SPECTRA AI-TB (`spectrapkdkn`)
dengan Auth Pengguna (E-mel & Google), Gerbang Laporan, Arkib GCS Peribadi (Dev-Only) & LHI 2025–2030.
#>
param(
    [string]$ProjectId = "",
    [string]$Region = "asia-southeast1",
    [string]$ServiceName = "spectrapkdkn",
    [string]$ArchiveBucket = "spectrapkdkn-dev-archive",
    [int]$MinInstances = 0
)

$ErrorActionPreference = "Continue"
$env:CLOUDSDK_METRICS_ENVIRONMENT = if ($env:CLOUDSDK_METRICS_ENVIRONMENT) {
    "$($env:CLOUDSDK_METRICS_ENVIRONMENT) datacloud.antigravity"
} else {
    "datacloud.antigravity"
}

function Invoke-GCloudChecked {
    param([string[]]$GCloudArgs)
    & gcloud @GCloudArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Arahan gcloud gagal (Exit Code $LASTEXITCODE): gcloud $($GCloudArgs -join ' ')"
    }
}

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "Google Cloud CLI (`gcloud`) tidak ditemui. Sila pasang Google Cloud SDK terlebih dahulu."
}

if ([string]::IsNullOrWhiteSpace($ProjectId)) {
    $ProjectId = (cmd /c "gcloud config get-value project 2>nul" | Out-String).Trim()
}
if ([string]::IsNullOrWhiteSpace($ProjectId) -or $ProjectId -eq "(unset)") {
    throw "Tiada Projek GCP aktif ditetapkan. Jalankan: gcloud config set project <PROJECT_ID_ANDA>"
}

Write-Host "=== Deploy SPECTRA AI-TB ($ServiceName) ke Google Cloud Run ($Region) ===" -ForegroundColor Cyan
Write-Host "Projek GCP: $ProjectId | Arkib Peribadi: gs://$ArchiveBucket | min-instances=$MinInstances"

# 1. Aktifkan API GCP yang diperlukan & pastikan Artifact Registry wujud
Invoke-GCloudChecked @(
    "services", "enable",
    "run.googleapis.com",
    "cloudbuild.googleapis.com",
    "artifactregistry.googleapis.com",
    "storage.googleapis.com",
    "identitytoolkit.googleapis.com",
    "--project", $ProjectId
)

cmd /c "gcloud artifacts repositories describe spectrapkdkn-repo --location $Region --project $ProjectId >nul 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Mencipta repositori Artifact Registry 'spectrapkdkn-repo' di $Region..." -ForegroundColor Yellow
    Invoke-GCloudChecked @(
        "artifacts", "repositories", "create", "spectrapkdkn-repo",
        "--repository-format=docker",
        "--location=$Region",
        "--description=SPECTRA AI-TB Cloud Run Container Images",
        "--project=$ProjectId"
    )
}

# 2. Pastikan Bucket GCS Peribadi (Dev-Only) wujud & dikunci daripada akses awam
cmd /c "gcloud storage buckets describe gs://$ArchiveBucket --project $ProjectId >nul 2>&1"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Mencipta bucket GCS peribadi gs://$ArchiveBucket di $Region (UBLA + PAP enforced)..." -ForegroundColor Yellow
    Invoke-GCloudChecked @(
        "storage", "buckets", "create", "gs://$ArchiveBucket",
        "--project=$ProjectId",
        "--location=$Region",
        "--uniform-bucket-level-access",
        "--public-access-prevention",
        "--soft-delete-duration=7d",
        "--enable-autoclass"
    )
}

Invoke-GCloudChecked @(
    "storage", "buckets", "update", "gs://$ArchiveBucket",
    "--project=$ProjectId",
    "--update-labels=data-class=phi-radiology,compliance=pdpa-kkm,app=spectrapkdkn,access-tier=dev-only"
)

$projectNumber = (cmd /c "gcloud projects describe $ProjectId --format=value(projectNumber) 2>nul" | Out-String).Trim()
$runSa = "$projectNumber-compute@developer.gserviceaccount.com"

Invoke-GCloudChecked @(
    "storage", "buckets", "add-iam-policy-binding", "gs://$ArchiveBucket",
    "--member=user:zero4eleven@gmail.com",
    "--role=roles/storage.admin",
    "--project=$ProjectId"
)
Invoke-GCloudChecked @(
    "storage", "buckets", "add-iam-policy-binding", "gs://$ArchiveBucket",
    "--member=serviceAccount:$runSa",
    "--role=roles/storage.objectAdmin",
    "--project=$ProjectId"
)

# 3. Kemas kini domain dibenarkan Firebase Auth supaya Google Sign-In berfungsi di spectrapkdkn.cloud.run
try {
    $accessToken = (cmd /c "gcloud auth print-access-token 2>nul" | Out-String).Trim()
    if (-not [string]::IsNullOrWhiteSpace($accessToken)) {
        $idHeaders = @{ Authorization = "Bearer $accessToken"; "x-goog-user-project" = $ProjectId }
        $cfgRes = Invoke-RestMethod -Uri "https://identitytoolkit.googleapis.com/admin/v2/projects/$ProjectId/config" -Headers $idHeaders
        $domains = [System.Collections.Generic.List[string]]::new()
        foreach ($d in ($cfgRes.authorizedDomains | Where-Object { $_ })) {
            if (-not $domains.Contains($d)) { $domains.Add($d) }
        }
        $neededDomains = @(
            "spectrapkdkn.cloud.run",
            "spectrapkdkn.web.app",
            "$ServiceName-$projectNumber.$Region.run.app",
            "localhost"
        )
        $changedDomains = $false
        foreach ($nd in $neededDomains) {
            if (-not $domains.Contains($nd)) {
                $domains.Add($nd)
                $changedDomains = $true
            }
        }
        if ($changedDomains) {
            $patchBody = @{ authorizedDomains = $domains.ToArray() } | ConvertTo-Json -Depth 4
            Invoke-RestMethod -Method Patch `
                -Uri "https://identitytoolkit.googleapis.com/admin/v2/projects/$ProjectId/config?updateMask=authorizedDomains" `
                -Headers ($idHeaders + @{ "Content-Type" = "application/json" }) `
                -Body $patchBody | Out-Null
            Write-Host "Domain Firebase Auth dikemaskini (termasuk spectrapkdkn.cloud.run)." -ForegroundColor Green
        }
    }
} catch {
    Write-Warning "Tidak dapat mengemas kini authorizedDomains secara automatik: $_"
}

# Baca SPECTRA_AUTH_SECRET sedia ada supaya sesi pengguna kekal sah selepas redeploy
$existingAuthSecret = ""
try {
    $svcJson = cmd /c "gcloud run services describe $ServiceName --region $Region --project $ProjectId --format=json 2>nul" | Out-String
    if ($svcJson.Trim().StartsWith("{")) {
        $svcObj = $svcJson | ConvertFrom-Json
        $envItems = $svcObj.spec.template.spec.containers[0].env
        $foundSec = $envItems | Where-Object { $_.name -eq "SPECTRA_AUTH_SECRET" } | Select-Object -First 1
        if ($foundSec) { $existingAuthSecret = [string]$foundSec.value }
    }
} catch {
    $existingAuthSecret = ""
}
if ([string]::IsNullOrWhiteSpace($existingAuthSecret)) {
    $bytes = New-Object byte[] 32
    [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    $existingAuthSecret = -join ($bytes | ForEach-Object { $_.ToString("x2") })
}

# 4. Bina & Deploy melalui Cloud Build (`E2_HIGHCPU_8`, sifar kebergantungan Docker tempatan)
Invoke-GCloudChecked @("builds", "submit", "--config", "cloudbuild.yaml", "--project", $ProjectId, ".")

# 5. Selaraskan min-instances, SPECTRA_AUTH_SECRET & OPENROUTER_API_KEY
$openRouterKey = $env:OPENROUTER_API_KEY
$envFile = Join-Path $PSScriptRoot "app-movil\backend-chat\.env"
if ([string]::IsNullOrWhiteSpace($openRouterKey) -and (Test-Path $envFile)) {
    $match = Select-String -Path $envFile -Pattern '^OPENROUTER_API_KEY=(.+)$' | Select-Object -First 1
    if ($match) {
        $openRouterKey = $match.Matches[0].Groups[1].Value.Trim().Trim('"').Trim("'")
    }
}

$envUpdates = @(
    "SPECTRA_AUTH_SECRET=$existingAuthSecret",
    "GCS_ARCHIVE_BUCKET=$ArchiveBucket",
    "GCS_ARCHIVE_ENABLED=1"
)
if (-not [string]::IsNullOrWhiteSpace($openRouterKey)) {
    $envUpdates += "OPENROUTER_API_KEY=$openRouterKey"
    Write-Host "Menyuntik OPENROUTER_API_KEY & SPECTRA_AUTH_SECRET ke Cloud Run..." -ForegroundColor Green
} else {
    Write-Host "[NOTA] OPENROUTER_API_KEY tidak ditemui; mod sandaran klinikal KKM aktif." -ForegroundColor Yellow
}

$updateArgs = @(
    "run", "services", "update", $ServiceName,
    "--region", $Region,
    "--project", $ProjectId,
    "--min-instances", "$MinInstances",
    "--update-env-vars", ($envUpdates -join ",")
)
Invoke-GCloudChecked $updateArgs

# 6. Papar URL Cloud Run sebenar, URL Arkib Pembangun & semak /ping
$serviceUrl = (cmd /c "gcloud run services describe $ServiceName --region $Region --project $ProjectId --format=value(status.url) 2>nul" | Out-String).Trim()
Write-Host "`n[BERJAYA] Aplikasi aktif di Cloud Run:" -ForegroundColor Green
Write-Host "  $serviceUrl" -ForegroundColor White
Write-Host "  Domain Anda: https://spectrapkdkn.cloud.run/home" -ForegroundColor White
Write-Host "`nArkib Peribadi Pembangun (Hanya Pembangun Sahaja Boleh Akses):" -ForegroundColor Cyan
Write-Host "  Gambar & Laporan : https://console.cloud.google.com/storage/browser/$ArchiveBucket/uploads?project=$ProjectId"
Write-Host "  Rekod Akaun      : https://console.cloud.google.com/storage/browser/$ArchiveBucket/users?project=$ProjectId"

try {
    $pingRes = Invoke-RestMethod -Uri "$serviceUrl/ping" -TimeoutSec 90
    Write-Host "`n[/ping OK] $($pingRes | ConvertTo-Json -Compress)" -ForegroundColor Green
} catch {
    Write-Warning "Semakan /ping mengambil masa untuk cold-start pertama: $_"
}
