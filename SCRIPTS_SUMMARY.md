# Service Management Scripts Summary

## Problem Solved

When restarting the BentoML service, old processes were remaining on port 3000, causing conflicts and preventing the new service from starting. This was particularly problematic when making code changes and wanting to restart the service.

## Solution

Created PowerShell scripts to automate service management, including automatic cleanup of processes on port 3000.

## Scripts Created

### 1. `start_service.ps1`
**Purpose**: Start the BentoML service with automatic port cleanup

**Usage:**
```powershell
.\start_service.ps1
```

**Features:**
- Automatically kills any processes on port 3000 before starting
- Uses `kill_port.ps1` for aggressive cleanup
- Activates virtual environment
- Verifies artifacts exist
- Verifies port is clear before starting
- Starts BentoML service

### 2. `stop_service.ps1`
**Purpose**: Stop the BentoML service

**Usage:**
```powershell
.\stop_service.ps1
```

**Features:**
- Finds all processes on port 3000
- Kills processes using multiple methods
- Handles child processes
- Verifies port is clear after stopping

### 3. `restart_service.ps1`
**Purpose**: Restart the BentoML service

**Usage:**
```powershell
.\restart_service.ps1
```

**Features:**
- Stops existing services
- Uses aggressive kill if needed
- Starts new service
- Perfect for when you make code changes

### 4. `kill_port.ps1`
**Purpose**: Aggressively kill all processes on a port

**Usage:**
```powershell
.\kill_port.ps1 -Port 3000
```

**Features:**
- Finds processes using multiple methods (netstat, Get-NetTCPConnection)
- Kills process trees (parent and child processes)
- Uses multiple kill methods (Stop-Process, taskkill /T)
- Handles BentoML's multiprocessing architecture
- Verifies port is clear

## How It Works

### Process Tree Killing

BentoML uses multiprocessing, which creates:
- Parent process (main BentoML service)
- Child processes (worker processes)

The scripts handle this by:
1. Finding all processes on port 3000
2. Identifying parent-child relationships
3. Killing child processes first
4. Killing parent processes
5. Using `taskkill /T` to kill process trees

### Multiple Kill Methods

The scripts use multiple methods to ensure processes are killed:
1. **Stop-Process** - PowerShell's native process stopping
2. **taskkill /F /PID /T** - Windows taskkill with tree killing
3. **Get-NetTCPConnection** - Alternative method to find processes
4. **Child process detection** - Finds and kills child processes

## Usage Examples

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

### Aggressive Cleanup
```powershell
.\kill_port.ps1 -Port 3000
.\start_service.ps1
```

## Workflow for Development

1. **Make code changes** to `service.py` or other files
2. **Restart the service:**
   ```powershell
   .\restart_service.ps1
   ```
3. **Test the changes** using Swagger UI or test script

The restart script automatically handles:
- Stopping old processes
- Clearing port 3000
- Starting new service with updated code

## Troubleshooting

### If Port 3000 is Still in Use

1. **Try the aggressive kill script:**
   ```powershell
   .\kill_port.ps1 -Port 3000
   ```

2. **Close terminal windows:**
   - Processes may be tied to terminal sessions
   - Close any terminals where BentoML was running

3. **Restart terminal:**
   ```powershell
   # Restart PowerShell and try again
   .\start_service.ps1
   ```

4. **Manual cleanup:**
   ```powershell
   # Find processes
   netstat -ano | findstr :3000 | findstr LISTENING
   
   # Kill specific process (replace <PID> with actual PID)
   taskkill /F /PID <PID> /T
   ```

### If Scripts Don't Work

1. **Check PowerShell execution policy:**
   ```powershell
   Get-ExecutionPolicy
   # If it's Restricted, run:
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   ```

2. **Run PowerShell as Administrator:**
   - Some processes may require elevated privileges

3. **Restart computer:**
   - Last resort if processes persist

## Benefits

1. **Automated cleanup** - No need to manually kill processes
2. **Handles multiprocessing** - Kills parent and child processes
3. **Multiple methods** - Uses various techniques to ensure cleanup
4. **Error handling** - Provides clear error messages
5. **Easy workflow** - Simple commands for start/stop/restart

## Technical Details

### Why Processes Persist

BentoML uses:
- Multiprocessing (creates child processes)
- Background workers
- Async processing
- Process pools

When stopping with CTRL+C, child processes may not always terminate cleanly, leaving the port in use.

### Process Tree Killing

The `/T` flag in `taskkill` kills the entire process tree:
```powershell
taskkill /F /PID <PID> /T
```

This ensures that if a parent process is killed, all child processes are also terminated.

### Port Verification

The scripts verify ports are clear by:
1. Checking with `netstat`
2. Checking with `Get-NetTCPConnection` (if available)
3. Multiple verification passes
4. Clear error messages if ports are still in use

## Best Practices

1. **Always use the scripts** instead of manual commands
2. **Use restart_service.ps1** when making code changes
3. **Check logs** if services don't start properly
4. **Verify port is clear** before starting: `netstat -ano | findstr :3000`
5. **Close terminal windows** if processes persist


