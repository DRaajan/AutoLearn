# Installation and Setup Guide

## System Requirements

### Minimum Requirements
- **OS**: Linux (Ubuntu 20.04+), macOS (10.15+), or Windows 10/11
- **Python**: 3.9 or higher
- **RAM**: 4 GB minimum, 8 GB recommended
- **Storage**: 2 GB for system + workspace
- **Permissions**: User-level for basic operations, admin for system-level features

### Recommended Requirements
- **OS**: Linux (Ubuntu 22.04) or macOS (12.0+)
- **Python**: 3.11+
- **RAM**: 16 GB
- **Storage**: 10 GB (for workspace and backups)
- **CPU**: Multi-core for parallel task execution

## Installation Steps

### 1. Clone or Download System

```bash
# If using git
git clone <repository-url>
cd autonomous-ai-system

# Or download the autonomous_ai_system.py file directly
```

### 2. Install Python Dependencies

#### Core Dependencies
```bash
pip install --upgrade pip

# Essential packages
pip install pyaudio opencv-python pillow pyautogui

# Data processing
pip install pandas numpy matplotlib seaborn

# Web and networking
pip install requests beautifulsoup4 flask fastapi

# Machine learning (optional but recommended)
pip install torch torchvision scikit-learn

# Additional utilities
pip install psutil pyyaml python-dotenv
```

#### Platform-Specific Dependencies

**Linux (Ubuntu/Debian)**:
```bash
# For audio support
sudo apt-get install portaudio19-dev python3-pyaudio

# For camera support  
sudo apt-get install libopencv-dev python3-opencv

# For screen capture
sudo apt-get install python3-tk python3-dev
```

**macOS**:
```bash
# Using Homebrew
brew install portaudio
pip install pyaudio

# For screen capture (should work out of box)
# For camera (may need to grant permissions in System Preferences)
```

**Windows**:
```bash
# Install Visual C++ redistributables first
# Download from: https://visualstudio.microsoft.com/downloads/

# Then install packages
pip install pipwin
pipwin install pyaudio
```

### 3. Create Requirements File

Create `requirements.txt`:
```txt
# Core system
pyaudio>=0.2.11
opencv-python>=4.5.0
Pillow>=9.0.0
pyautogui>=0.9.53
psutil>=5.9.0

# Data and analysis
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0

# Web and networking
requests>=2.26.0
beautifulsoup4>=4.10.0
flask>=2.0.0
fastapi>=0.70.0
uvicorn>=0.15.0

# Machine Learning (optional)
torch>=2.0.0
torchvision>=0.15.0
scikit-learn>=1.0.0
tensorflow>=2.10.0

# Development
pytest>=7.0.0
black>=22.0.0
pylint>=2.12.0
```

Install all at once:
```bash
pip install -r requirements.txt
```

### 4. Configure System

Create `config.json` in the same directory:

```json
{
    "workspace_dir": "~/ai_workspace",
    "code_backup_dir": "~/ai_code_backup",
    "enable_microphone": true,
    "enable_speaker": true,
    "enable_camera": true,
    "enable_screen": true,
    "file_system_access": true,
    "command_execution": true,
    "self_modification": true,
    "log_level": "INFO",
    "virtual_position": [0.0, 0.0, 0.0],
    "virtual_orientation": [0.0, 0.0, 0.0]
}
```

### 5. Set Permissions

#### Linux/macOS
```bash
# Make executable
chmod +x autonomous_ai_system.py

# Grant microphone access (if needed)
# On macOS: System Preferences → Security & Privacy → Microphone

# Grant camera access (if needed)
# On macOS: System Preferences → Security & Privacy → Camera
```

#### Windows
```powershell
# Run as Administrator for full system access
# Right-click → Run as administrator
```

### 6. Verify Installation

```bash
python autonomous_ai_system.py
```

Expected output:
```
======================================================================
ADVANCED AUTONOMOUS AI SYSTEM - DEMONSTRATION
======================================================================

1. System Status:
----------------------------------------------------------------------
{
  "hardware": {
    "microphone": true,
    "speaker": true,
    "camera": true,
    "screen": true
  },
  "capabilities": {
    "classes": [...],
    "functions": [...],
    ...
  }
}
...
```

## Configuration Options

### Hardware Access

Enable/disable hardware components:

```python
config = SystemConfig(
    enable_microphone=True,   # Audio input
    enable_speaker=True,      # Audio output
    enable_camera=True,       # Video input
    enable_screen=True        # Screen capture
)
```

### Security Settings

```python
config = SystemConfig(
    file_system_access=True,      # Can read/write files
    command_execution=True,       # Can run system commands
    self_modification=True        # Can modify own code
)
```

**Warning**: Setting `self_modification=True` allows the AI to change its own code. Only enable in trusted environments.

### Virtual Embodiment

```python
config = SystemConfig(
    virtual_position=(0.0, 0.0, 0.0),      # Starting position
    virtual_orientation=(0.0, 0.0, 0.0)    # Starting orientation
)
```

### Logging

```python
config = SystemConfig(
    log_level="DEBUG"    # DEBUG, INFO, WARNING, ERROR, CRITICAL
)
```

## Directory Structure

After installation, the system creates:

```
~/ai_workspace/              # Main workspace
├── temp/                    # Temporary files
├── projects/               # Project directories
│   ├── web_project/
│   ├── data_analysis/
│   └── general/
├── data/                   # Data storage
└── logs/                   # System logs
    └── ai_system.log

~/ai_code_backup/           # Code backups (if self-modification enabled)
├── backup_1675689234.py
├── backup_1675689567.py
└── ...
```

## Troubleshooting

### Audio Issues

**Problem**: `ImportError: No module named 'pyaudio'`

**Solution**:
```bash
# Linux
sudo apt-get install portaudio19-dev
pip install pyaudio

# macOS
brew install portaudio
pip install pyaudio

# Windows
pip install pipwin
pipwin install pyaudio
```

### Camera Issues

**Problem**: Camera not detected

**Solution**:
1. Check permissions in system settings
2. Verify camera is not in use by another app
3. Try different camera index:
   ```python
   cap = cv2.VideoCapture(1)  # Try index 1, 2, etc.
   ```

### Permission Errors

**Problem**: `PermissionError: [Errno 13] Permission denied`

**Solution**:
```bash
# Linux/macOS: Run with sudo (not recommended for security)
sudo python autonomous_ai_system.py

# Better: Change file permissions
chmod 755 /path/to/file

# Or configure to use home directory only
config.workspace_dir = Path.home() / "ai_workspace"
```

### Import Errors

**Problem**: `ModuleNotFoundError: No module named 'X'`

**Solution**:
```bash
# Install missing module
pip install X

# Or install all requirements
pip install -r requirements.txt
```

### Out of Memory

**Problem**: System crashes or becomes slow

**Solution**:
1. Reduce parallel operations
2. Increase system RAM
3. Use resource limits:
   ```python
   import resource
   resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**3, -1))  # 4GB limit
   ```

## Security Best Practices

### 1. Workspace Isolation

Always configure workspace in user directory:
```python
config.workspace_dir = Path.home() / "ai_workspace"
```

### 2. Command Validation

Before enabling command execution, understand risks:
```python
# Safer: Whitelist approach
ALLOWED_COMMANDS = ['ls', 'cat', 'grep', 'find']

def validate_command(cmd):
    base_cmd = cmd.split()[0]
    return base_cmd in ALLOWED_COMMANDS
```

### 3. Self-Modification Safety

Enable only in development:
```python
# Production
config.self_modification = False

# Development  
config.self_modification = True
```

### 4. Audit Logging

Always keep logs:
```python
config.log_level = "INFO"  # Minimum recommended
```

Review logs regularly:
```bash
tail -f ~/ai_workspace/logs/ai_system.log
```

## Advanced Setup

### Using Virtual Environment

```bash
# Create virtual environment
python -m venv ai_env

# Activate
source ai_env/bin/activate  # Linux/macOS
ai_env\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run system
python autonomous_ai_system.py
```

### Docker Deployment

Create `Dockerfile`:
```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    portaudio19-dev \
    libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY autonomous_ai_system.py .
COPY config.json .

# Create workspace
RUN mkdir -p /ai_workspace

# Run
CMD ["python", "autonomous_ai_system.py"]
```

Build and run:
```bash
docker build -t autonomous-ai .
docker run -it --rm \
    -v $(pwd)/ai_workspace:/ai_workspace \
    autonomous-ai
```

### Cloud Deployment

For cloud deployment (AWS, GCP, Azure):

1. Use cloud storage for workspace
2. Configure API endpoints
3. Set up authentication
4. Use serverless functions for task execution

Example AWS configuration:
```python
import boto3

config = SystemConfig(
    workspace_dir=Path("/mnt/efs/ai_workspace"),  # EFS mount
)

# Use S3 for backups
s3 = boto3.client('s3')
```

## Performance Tuning

### 1. Enable Caching

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def expensive_operation(param):
    # Cached results
    pass
```

### 2. Parallel Processing

```python
from concurrent.futures import ThreadPoolExecutor

config.max_workers = 4  # Adjust based on CPU cores
```

### 3. Resource Monitoring

```python
import psutil

def monitor_resources():
    cpu = psutil.cpu_percent()
    memory = psutil.virtual_memory().percent
    disk = psutil.disk_usage('/').percent
    
    if memory > 90:
        trigger_cleanup()
```

## Next Steps

After installation:

1. Run the demonstration: `python autonomous_ai_system.py`
2. Try interactive mode: Uncomment the interactive mode section
3. Read the ARCHITECTURE.md for detailed system understanding
4. Experiment with simple tasks
5. Gradually enable more advanced features

## Support

For issues, questions, or contributions:
- Check ARCHITECTURE.md for technical details
- Review troubleshooting section above
- Check logs in `~/ai_workspace/logs/`
- Enable DEBUG logging for detailed information

## Safety Notice

This system has powerful capabilities. Always:
- Test in isolated environment first
- Review generated code before execution
- Keep backups of important data
- Monitor system logs
- Use appropriate security configurations

Never:
- Run untrusted code modifications
- Enable all permissions in production
- Ignore security warnings
- Skip backup procedures