# BentoML Service Management

## Problem

When restarting the BentoML service, old processes may still be running on port 3000, causing conflicts and preventing the new service from starting.

## Solution

We've created PowerShell scripts to manage the BentoML service lifecycle, including automatic cleanup of processes on port 3000.

## Scripts

### 1. `start_service.ps1` - Start the Service

**Usage:**
```powershell
.\start_service.ps1
```

**What it does:**
- Automatically kills any processes on port 3000
- Activates the virtual environment
- Verifies artifacts exist
- Starts the BentoML service

**Features:**
- Uses `kill_port.ps1` for aggressive process cleanup
- Verifies port is clear before starting
- Provides clear error messages if something goes wrong

### 2. `stop_service.ps1` - Stop the Service

**Usage:**
```powershell
.\stop_service.ps1
```

**What it does:**
- Finds all processes on port 3000
- Attempts to gracefully stop them
- Uses multiple methods (Stop-Process, taskkill) to ensure cleanup
- Verifies port is clear after stopping

### 3. `restart_service.ps1` - Restart the Service

**Usage:**
```powershell
.\restart_service.ps1
```

**What it does:**
- Stops any existing services
- Waits for ports to be released
- If port is still in use, uses aggressive kill
- Starts a new service

### 4. `kill_port.ps1` - Aggressive Port Cleanup

**Usage:**
```powershell
.\kill_port.ps1 -Port 3000
```

**What it does:**
- Finds processes using netstat and Get-NetTCPConnection
- Kills process trees (parent and child processes)
- Uses multiple methods to ensure cleanup
- Handles BentoML's multiprocessing architecture

**Why it's needed:**
BentoML uses multiprocessing, which creates child processes. The kill_port script ensures both parent and child processes are killed, preventing port conflicts.

## Workflow

### Normal Startup
```powershell
.\start_service.ps1
```

### After Code Changes
```powershell
.\restart_service.ps1
```

### Manual Stop
```powershell
.\stop_service.ps1
```

### If Port is Still in Use
```powershell
.\kill_port.ps1 -Port 3000
.\start_service.ps1
```

## Troubleshooting

### Port 3000 Still in Use

If port 3000 is still in use after running the scripts:

1. **Check for remaining processes:**
   ```powershell
   netstat -ano | findstr :3000 | findstr LISTENING
   ```

2. **Manually kill processes:**
   ```powershell
   taskkill /F /PID <PID> /T
   ```

3. **Close terminal windows:**
   - Close any terminal windows where BentoML was running
   - The processes might be tied to those terminal sessions

4. **Restart terminal:**
   - Sometimes processes persist in the background
   - Restarting PowerShell/terminal can help

5. **Last resort:**
   - Restart your computer if processes persist

### Multiple Processes on Port 3000

BentoML uses multiprocessing, so you may see multiple processes:
- Parent process (main BentoML service)
- Child processes (worker processes)
- The scripts handle this by killing process trees

### Permission Errors

If you get permission errors:
- Run PowerShell as Administrator
- Some processes may require elevated privileges to kill

## Best Practices

1. **Always use the scripts** instead of manual commands
2. **Use restart_service.ps1** when making code changes
3. **Check logs** if services don't start properly
4. **Verify port is clear** before starting: `netstat -ano | findstr :3000`

## Technical Details

### Why Processes Persist

BentoML uses:
- Multiprocessing (creates child processes)
- Background workers
- Async processing

When you stop the service with CTRL+C, child processes may not always terminate cleanly, leaving the port in use.

### How kill_port.ps1 Works

1. Finds all processes using port 3000
2. Identifies parent-child relationships
3. Kills child processes first
4. Kills parent processes
5. Uses `taskkill /T` flag to kill process trees
6. Verifies port is clear

### Process Tree Killing

The `/T` flag in `taskkill` kills the entire process tree:
```powershell
taskkill /F /PID <PID> /T
```

This ensures that if a parent process is killed, all child processes are also terminated.


