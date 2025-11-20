# PowerShell script to stop BentoML service on port 3000

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Stopping BentoML Service" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

Write-Host "`nChecking for processes on port 3000..." -ForegroundColor Yellow

# Get all processes listening on port 3000
$processes = netstat -ano | findstr :3000 | findstr LISTENING

if ($processes) {
    Write-Host "Found processes on port 3000. Stopping them..." -ForegroundColor Yellow
    
    $processIds = @()
    $processes | ForEach-Object {
        $processId = ($_ -split '\s+')[-1]
        if ($processId -and $processId -match '^\d+$') {
            $processIds += [int]$processId
        }
    }
    
    # Remove duplicates
    $processIds = $processIds | Select-Object -Unique
    
    foreach ($processId in $processIds) {
        Write-Host "  Stopping process PID: $processId" -ForegroundColor Gray
        try {
            # Try to get the process
            $proc = Get-Process -Id $processId -ErrorAction SilentlyContinue
            if ($proc) {
                # Try graceful stop first
                Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 200
            }
        } catch {
            # If that fails, try taskkill
            try {
                $null = taskkill /F /PID $processId 2>&1
            } catch {
                Write-Host "    Warning: Could not stop PID $processId" -ForegroundColor DarkYellow
            }
        }
        
        # Also try taskkill as a backup
        try {
            $null = taskkill /F /PID $processId 2>&1
        } catch {
            # Ignore errors
        }
    }
    
    # Wait for ports to be released
    Write-Host "`nWaiting for ports to be released..." -ForegroundColor Yellow
    Start-Sleep -Seconds 3
    
    # Try one more aggressive kill for any remaining processes
    $remaining = netstat -ano | findstr :3000 | findstr LISTENING
    if ($remaining) {
        Write-Host "Attempting to kill remaining processes..." -ForegroundColor Yellow
        $remaining | ForEach-Object {
            $processId = ($_ -split '\s+')[-1]
            if ($processId -and $processId -match '^\d+$') {
                try {
                    $null = taskkill /F /PID $processId 2>&1
                    Write-Host "  Killed remaining process PID: $processId" -ForegroundColor Gray
                } catch {
                    Write-Host "  Could not kill PID: $processId" -ForegroundColor DarkYellow
                }
            }
        }
        Start-Sleep -Seconds 2
    }
    
    # Final verification
    $finalCheck = netstat -ano | findstr :3000 | findstr LISTENING
    if ($finalCheck) {
        Write-Host "`nWarning: Some processes may still be using port 3000" -ForegroundColor Red
        Write-Host "Remaining processes:" -ForegroundColor Yellow
        $finalCheck | ForEach-Object { 
            $processId = ($_ -split '\s+')[-1]
            Write-Host "  PID: $processId - $_" -ForegroundColor Gray 
        }
        Write-Host "`nYou may need to:" -ForegroundColor Yellow
        Write-Host "  1. Restart your terminal" -ForegroundColor Yellow
        Write-Host "  2. Manually kill the processes using: taskkill /F /PID <PID>" -ForegroundColor Yellow
        Write-Host "  3. Or restart your computer if the processes persist" -ForegroundColor Yellow
    } else {
        Write-Host "`nPort 3000 is now clear." -ForegroundColor Green
        Write-Host "All BentoML services have been stopped." -ForegroundColor Green
    }
} else {
    Write-Host "No processes found on port 3000." -ForegroundColor Green
}

Write-Host "`n=========================================" -ForegroundColor Cyan
