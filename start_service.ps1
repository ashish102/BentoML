# PowerShell script to start BentoML service
# This script kills any processes on port 3000 before starting the service

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Starting BentoML Service" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# Stop any existing processes on port 3000
# Use the dedicated kill_port script if available, otherwise use inline function
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$killPortScript = Join-Path $scriptDir "kill_port.ps1"

if (Test-Path $killPortScript) {
    Write-Host "Using kill_port.ps1 script..." -ForegroundColor Yellow
    & $killPortScript -Port 3000
} else {
    Write-Host "kill_port.ps1 not found, using inline function..." -ForegroundColor Yellow
    # Inline function as fallback
    $processes = netstat -ano | findstr :3000 | findstr LISTENING
    if ($processes) {
        Write-Host "Found processes on port 3000. Stopping them..." -ForegroundColor Yellow
        $processes | ForEach-Object {
            $processId = ($_ -split '\s+')[-1]
            if ($processId -and $processId -match '^\d+$') {
                Write-Host "  Killing PID: $processId" -ForegroundColor Gray
                taskkill /F /PID $processId 2>&1 | Out-Null
            }
        }
        Start-Sleep -Seconds 3
    }
}

# Change to the BentoML directory
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

# Activate virtual environment
Write-Host "`nActivating virtual environment..." -ForegroundColor Yellow
if (Test-Path ".venv\Scripts\Activate.ps1") {
    . .venv\Scripts\Activate.ps1
    Write-Host "Virtual environment activated." -ForegroundColor Green
} else {
    Write-Host "Error: Virtual environment not found!" -ForegroundColor Red
    Write-Host "Please run: uv venv" -ForegroundColor Red
    exit 1
}

# Check if artifacts exist
if (-not (Test-Path "artifacts")) {
    Write-Host "`nWarning: Artifacts directory not found!" -ForegroundColor Red
    Write-Host "Please train the model first: python train_model.py" -ForegroundColor Red
    exit 1
}

# Verify port is clear one more time before starting
$portCheck = netstat -ano | findstr :3000 | findstr LISTENING
if ($portCheck) {
    Write-Host "`nError: Port 3000 is still in use!" -ForegroundColor Red
    Write-Host "Please run: .\stop_service.ps1" -ForegroundColor Yellow
    Write-Host "Or manually kill the processes and try again." -ForegroundColor Yellow
    exit 1
}

# Start the service
Write-Host "`nStarting BentoML service..." -ForegroundColor Yellow
Write-Host "Service will be available at: http://localhost:3000" -ForegroundColor Cyan
Write-Host "Swagger UI will be available at: http://localhost:3000/docs" -ForegroundColor Cyan
Write-Host "`nPress CTRL+C to stop the service" -ForegroundColor Yellow
Write-Host "=========================================`n" -ForegroundColor Cyan

try {
    bentoml serve service:ModelService --host 0.0.0.0 --port 3000
} catch {
    Write-Host "`nError starting service: $_" -ForegroundColor Red
    exit 1
}
