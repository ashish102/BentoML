# PowerShell script to restart BentoML service
# This script stops any existing services and starts a new one

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Restarting BentoML Service" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# Get the directory where this script is located
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# First, stop any existing services
Write-Host "`nStep 1: Stopping existing services..." -ForegroundColor Yellow
& "$scriptDir\stop_service.ps1"

# Wait a bit for ports to be released
Start-Sleep -Seconds 3

# Verify port is clear
$portCheck = netstat -ano | findstr :3000 | findstr LISTENING
if ($portCheck) {
    Write-Host "`nWarning: Port 3000 is still in use. Using aggressive kill..." -ForegroundColor Yellow
    & "$scriptDir\kill_port.ps1" -Port 3000
    Start-Sleep -Seconds 2
}

# Then start the service
Write-Host "`nStep 2: Starting new service..." -ForegroundColor Yellow
& "$scriptDir\start_service.ps1"

