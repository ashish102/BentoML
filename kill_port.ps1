# Aggressive script to kill all processes on port 3000
# This script uses multiple methods to ensure processes are killed

param(
    [int]$Port = 3000
)

Write-Host "=========================================" -ForegroundColor Cyan
Write-Host "Killing processes on port $Port" -ForegroundColor Cyan
Write-Host "=========================================" -ForegroundColor Cyan

# Get all process IDs using the port
$processIds = @()

# Method 1: Use netstat
Write-Host "`nFinding processes using netstat..." -ForegroundColor Yellow
$processes = netstat -ano | findstr ":$Port" | findstr LISTENING
if ($processes) {
    $processes | ForEach-Object {
        $processId = ($_ -split '\s+')[-1]
        if ($processId -and $processId -match '^\d+$') {
            $processIds += [int]$processId
        }
    }
}

# Method 2: Use Get-NetTCPConnection if available
try {
    $connections = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue | Where-Object { $_.State -eq "Listen" }
    if ($connections) {
        $connections | ForEach-Object {
            $processId = $_.OwningProcess
            if ($processId) {
                $processIds += $processId
            }
        }
    }
} catch {
    # Get-NetTCPConnection not available, skip
}

# Remove duplicates
$processIds = $processIds | Select-Object -Unique

if ($processIds.Count -eq 0) {
    Write-Host "`nNo processes found on port $Port." -ForegroundColor Green
    Write-Host "=========================================" -ForegroundColor Cyan
    exit 0
}

Write-Host "Found $($processIds.Count) process(es): $($processIds -join ', ')" -ForegroundColor Yellow

# Function to kill a process and its children
function Kill-ProcessTree {
    param([int]$ProcessId)
    
    $killed = $false
    
    # First, try to kill child processes
    try {
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $ProcessId" -ErrorAction SilentlyContinue
        foreach ($child in $children) {
            try {
                Write-Host "    Killing child process PID: $($child.ProcessId)" -ForegroundColor Gray
                Stop-Process -Id $child.ProcessId -Force -ErrorAction SilentlyContinue
                Start-Sleep -Milliseconds 100
            } catch {
                try {
                    taskkill /F /PID $child.ProcessId /T 2>&1 | Out-Null
                } catch {
                    # Ignore
                }
            }
        }
    } catch {
        # Ignore errors getting children
    }
    
    # Then kill the main process
    try {
        $proc = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
        if ($proc) {
            Write-Host "    Killing main process PID: $ProcessId" -ForegroundColor Gray
            # Use taskkill with /T to kill the process tree
            $result = taskkill /F /PID $ProcessId /T 2>&1
            if ($LASTEXITCODE -eq 0) {
                $killed = $true
            } else {
                # Try Stop-Process as backup
                Stop-Process -Id $ProcessId -Force -ErrorAction SilentlyContinue
                $killed = $true
            }
        }
    } catch {
        # Try taskkill directly
        try {
            taskkill /F /PID $ProcessId /T 2>&1 | Out-Null
            $killed = $true
        } catch {
            # Ignore
        }
    }
    
    return $killed
}

# Kill all processes
Write-Host "`nKilling processes..." -ForegroundColor Yellow
foreach ($processId in $processIds) {
    Write-Host "  Processing PID: $processId" -ForegroundColor Gray
    $killed = Kill-ProcessTree -ProcessId $processId
    if ($killed) {
        Write-Host "    Process $processId killed successfully" -ForegroundColor Green
    } else {
        Write-Host "    Warning: Could not kill PID $processId" -ForegroundColor DarkYellow
    }
}

# Wait for ports to be released
Write-Host "`nWaiting for ports to be released..." -ForegroundColor Yellow
Start-Sleep -Seconds 4

# Verify port is clear
$remaining = netstat -ano | findstr ":$Port" | findstr LISTENING
if ($remaining) {
    Write-Host "`nAttempting final cleanup..." -ForegroundColor Yellow
    # One more aggressive attempt
    $remaining | ForEach-Object {
        $processId = ($_ -split '\s+')[-1]
        if ($processId -and $processId -match '^\d+$') {
            Write-Host "  Final attempt on PID: $processId" -ForegroundColor Gray
            # Kill process tree aggressively
            taskkill /F /PID $processId /T 2>&1 | Out-Null
            # Also try to find and kill by name if it's Python/BentoML
            try {
                $proc = Get-Process -Id $processId -ErrorAction SilentlyContinue
                if ($proc -and ($proc.ProcessName -eq "python" -or $proc.ProcessName -eq "bentoml")) {
                    # Kill all processes with the same name
                    Get-Process -Name $proc.ProcessName -ErrorAction SilentlyContinue | 
                        Where-Object { $_.Path -like "*BentoML*" } | 
                        Stop-Process -Force -ErrorAction SilentlyContinue
                }
            } catch {
                # Ignore
            }
        }
    }
    Start-Sleep -Seconds 2
}

# Final verification
$finalCheck = netstat -ano | findstr ":$Port" | findstr LISTENING
if ($finalCheck) {
    Write-Host "`nWarning: Could not completely clear port $Port" -ForegroundColor Red
    Write-Host "Remaining processes:" -ForegroundColor Yellow
    $finalCheck | ForEach-Object { 
        $processId = ($_ -split '\s+')[-1]
        Write-Host "  PID: $processId" -ForegroundColor Gray 
    }
    Write-Host "`nYou may need to:" -ForegroundColor Yellow
    Write-Host "  1. Close the terminal window where BentoML is running" -ForegroundColor Yellow
    Write-Host "  2. Restart your terminal" -ForegroundColor Yellow
    Write-Host "  3. Or manually kill: taskkill /F /PID <PID> /T" -ForegroundColor Yellow
    Write-Host "=========================================" -ForegroundColor Cyan
    exit 1
} else {
    Write-Host "`nPort $Port is now clear!" -ForegroundColor Green
    Write-Host "=========================================" -ForegroundColor Cyan
    exit 0
}
