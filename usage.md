# Usage Examples and Quick Start Guide

## Quick Start

### Basic Usage

```python
from autonomous_ai_system import AutonomousAISystem, SystemConfig

# Initialize system
config = SystemConfig()
ai = AutonomousAISystem(config)

# Execute a task
result = ai.execute_task("Create a Python script for data analysis")

print(f"Success: {result['success']}")
print(f"Output: {result['output']}")
```

### Interactive Mode

```python
# Start interactive session
ai.interactive_mode()

# Then use commands:
# > task Create a web scraper
# > status
# > quit
```

## Complete Examples

### Example 1: Autonomous File Organization

```python
"""
Task: Organize messy download folder
The AI will analyze files and create appropriate structure
"""

from autonomous_ai_system import AutonomousAISystem, SystemConfig
from pathlib import Path

def organize_downloads():
    # Initialize
    ai = AutonomousAISystem()
    
    # Task description
    task = """
    Organize my downloads folder by:
    1. Create folders for different file types (images, documents, videos, code)
    2. Move files to appropriate folders
    3. Create a summary report of what was organized
    """
    
    # Execute
    result = ai.execute_task(task)
    
    # The AI will:
    # - Analyze downloads folder
    # - Create category folders
    # - Move files intelligently
    # - Generate summary
    
    print(f"Organization complete: {result}")

if __name__ == "__main__":
    organize_downloads()
```

### Example 2: Voice-Controlled Data Analysis

```python
"""
Task: Voice command for data analysis
The AI listens, understands, and performs analysis
"""

from autonomous_ai_system import AutonomousAISystem, SystemConfig

def voice_controlled_analysis():
    config = SystemConfig(
        enable_microphone=True,
        enable_speaker=True
    )
    ai = AutonomousAISystem(config)
    
    # Listen for voice command
    print("Listening...")
    audio_data = ai.hardware.access_microphone(duration=5.0)
    
    # Convert speech to text (requires speech recognition)
    # For this example, simulating with text:
    voice_command = "Analyze the sales data from last quarter and create visualizations"
    
    # Execute the command
    result = ai.execute_task(voice_command)
    
    # AI will:
    # 1. Find sales data files
    # 2. Load and analyze data
    # 3. Generate visualizations
    # 4. Create summary report
    # 5. Optionally speak results
    
    print(result)

if __name__ == "__main__":
    voice_controlled_analysis()
```

### Example 3: Automated Web Scraping Project

```python
"""
Task: Create complete web scraping project from description
The AI generates full project with proper structure
"""

from autonomous_ai_system import AutonomousAISystem

def create_scraping_project():
    ai = AutonomousAISystem()
    
    task = """
    Create a web scraping project that:
    1. Scrapes product data from an e-commerce site
    2. Stores data in SQLite database
    3. Includes error handling and rate limiting
    4. Has a CLI interface
    5. Includes tests and documentation
    """
    
    result = ai.execute_task(task)
    
    # AI generates:
    # project/
    # ├── scraper/
    # │   ├── __init__.py
    # │   ├── spider.py
    # │   ├── parser.py
    # │   └── database.py
    # ├── tests/
    # │   └── test_scraper.py
    # ├── cli.py
    # ├── requirements.txt
    # ├── README.md
    # └── config.yaml
    
    print(f"Project created at: {result['output']}")

if __name__ == "__main__":
    create_scraping_project()
```

### Example 4: Self-Improvement Cycle

```python
"""
Task: AI analyzes and improves its own performance
Demonstrates self-awareness and self-modification
"""

from autonomous_ai_system import AutonomousAISystem, SystemConfig

def self_improvement_cycle():
    config = SystemConfig(
        self_modification=True  # Enable self-modification
    )
    ai = AutonomousAISystem(config)
    
    # Step 1: Self-analysis
    print("=== Self-Analysis ===")
    capabilities = ai.self_aware.introspect_capabilities()
    print(f"Current capabilities: {len(capabilities['classes'])} classes")
    
    # Step 2: Identify improvement area
    task = "Analyze my code and identify performance bottlenecks"
    analysis = ai.execute_task(task)
    
    # Step 3: Create improvement plan
    improvement_task = """
    Based on the analysis:
    1. Add caching to frequently called methods
    2. Optimize file reading operations
    3. Add parallel processing where applicable
    """
    
    # Step 4: Self-modify (with backup)
    print("\n=== Self-Modification ===")
    success = ai.self_aware.modify_self(improvement_task)
    
    if success:
        print("Self-modification complete!")
        print(f"Backup created at: {ai.config.code_backup_dir}")
    
    # Step 5: Verify improvements
    new_capabilities = ai.self_aware.introspect_capabilities()
    print(f"\nNew capabilities: {len(new_capabilities['classes'])} classes")

if __name__ == "__main__":
    self_improvement_cycle()
```

### Example 5: Multi-Modal Task Execution

```python
"""
Task: Use camera and screen capture for visual analysis
Demonstrates hardware integration
"""

from autonomous_ai_system import AutonomousAISystem, SystemConfig
import time

def visual_analysis_task():
    config = SystemConfig(
        enable_camera=True,
        enable_screen=True
    )
    ai = AutonomousAISystem(config)
    
    # Capture current screen
    print("Capturing screen...")
    screen = ai.hardware.capture_screen()
    
    # Capture from camera
    print("Capturing from camera...")
    camera_frames = ai.hardware.access_camera(duration=2.0)
    
    # Task: Analyze both inputs
    task = """
    Compare what's on the screen with what the camera sees.
    Identify any discrepancies or interesting patterns.
    """
    
    # In advanced version, would process images with CV/ML
    # For now, demonstrating the capability exists
    
    result = ai.execute_task(task)
    print(result)

if __name__ == "__main__":
    visual_analysis_task()
```

### Example 6: Intelligent Code Generator

```python
"""
Task: Generate optimal code based on requirements
Demonstrates task-to-program mapping
"""

from autonomous_ai_system import AutonomousAISystem

def intelligent_code_generation():
    ai = AutonomousAISystem()
    
    requirements = """
    Create a high-performance REST API that:
    - Handles authentication with JWT
    - Connects to PostgreSQL database
    - Includes rate limiting
    - Has comprehensive error handling
    - Includes API documentation
    - Has monitoring and logging
    - Is containerized with Docker
    """
    
    result = ai.execute_task(requirements)
    
    # AI will:
    # 1. Analyze requirements
    # 2. Select optimal language (likely Python with FastAPI or Go)
    # 3. Choose appropriate libraries
    # 4. Generate complete codebase
    # 5. Create Dockerfile and docker-compose
    # 6. Generate tests
    # 7. Create documentation
    
    print(f"API generated: {result}")

if __name__ == "__main__":
    intelligent_code_generation()
```

### Example 7: System Administration Tasks

```python
"""
Task: Autonomous system maintenance
Demonstrates OS command mastery
"""

from autonomous_ai_system import AutonomousAISystem

def system_maintenance():
    ai = AutonomousAISystem()
    
    # Define maintenance tasks
    tasks = [
        "Check disk usage and clean up temporary files",
        "Analyze running processes and identify resource hogs",
        "Check for system updates",
        "Backup important configuration files",
        "Monitor network connections"
    ]
    
    results = []
    for task in tasks:
        print(f"\nExecuting: {task}")
        result = ai.execute_task(task)
        results.append(result)
        
        if result['success']:
            print(f"✓ {task} - Complete")
        else:
            print(f"✗ {task} - Failed: {result['error']}")
    
    # Generate maintenance report
    report_task = "Create a system maintenance report from the results"
    report = ai.execute_task(report_task)
    
    print("\n=== Maintenance Report ===")
    print(report)

if __name__ == "__main__":
    system_maintenance()
```

### Example 8: Virtual Embodiment Demonstration

```python
"""
Task: Navigate virtual space to organize resources
Demonstrates virtual embodiment
"""

from autonomous_ai_system import AutonomousAISystem

def virtual_navigation():
    ai = AutonomousAISystem()
    
    # Create virtual environment
    ai.embodiment.add_virtual_object(
        name="DataRepository",
        position=[10, 0, 0],
        properties={'type': 'database', 'size': 'large'}
    )
    
    ai.embodiment.add_virtual_object(
        name="CodeBase",
        position=[0, 10, 0],
        properties={'type': 'repository', 'language': 'python'}
    )
    
    ai.embodiment.add_virtual_object(
        name="UserInterface",
        position=[-10, 0, 0],
        properties={'type': 'ui', 'framework': 'react'}
    )
    
    # Navigate to each object
    for obj in ai.embodiment.virtual_space['objects']:
        print(f"\nNavigating to {obj['name']}...")
        ai.embodiment.move_to(*obj['position'])
        
        # Sense environment
        perception = ai.embodiment.sense_virtual_space()
        print(f"Current position: {perception['position']}")
        print(f"Nearby objects: {len(perception['nearby_objects'])}")
        
        # Perform action based on object
        task = f"Interact with {obj['name']}"
        result = ai.execute_task(task)
        print(f"Action result: {result['success']}")

if __name__ == "__main__":
    virtual_navigation()
```

### Example 9: Continuous Learning Loop

```python
"""
Task: Learn from past tasks to improve future performance
Demonstrates learning capability
"""

from autonomous_ai_system import AutonomousAISystem
import json

def continuous_learning():
    ai = AutonomousAISystem()
    
    # Define learning tasks
    learning_tasks = [
        "Analyze CSV data and find patterns",
        "Analyze JSON data and find patterns",
        "Analyze XML data and find patterns"
    ]
    
    # Execute and learn from each
    for i, task in enumerate(learning_tasks):
        print(f"\n=== Task {i+1}: {task} ===")
        
        # Execute
        result = ai.execute_task(task)
        
        # Extract learnings
        if result['success']:
            # AI learns optimal approach for this type of task
            print(f"✓ Completed. Confidence: {result.get('confidence', 'N/A')}")
            
            # Check task history to see improvement
            if len(ai.task_history) > 1:
                previous = ai.task_history[-2]
                current = ai.task_history[-1]
                
                time_improvement = previous['duration'] - current['duration']
                if time_improvement > 0:
                    print(f"⚡ {time_improvement:.2f}s faster than similar task")
    
    # Summary of learnings
    print("\n=== Learning Summary ===")
    print(f"Total tasks executed: {len(ai.task_history)}")
    
    # Analyze patterns
    task_types = {}
    for task in ai.task_history:
        task_type = task['result'].get('task_type', 'unknown')
        if task_type not in task_types:
            task_types[task_type] = []
        task_types[task_type].append(task['duration'])
    
    print("\nAverage execution time by type:")
    for task_type, durations in task_types.items():
        avg_duration = sum(durations) / len(durations)
        print(f"  {task_type}: {avg_duration:.2f}s")

if __name__ == "__main__":
    continuous_learning()
```

### Example 10: Complex Multi-Step Workflow

```python
"""
Task: Complete end-to-end data pipeline
Demonstrates orchestration of multiple capabilities
"""

from autonomous_ai_system import AutonomousAISystem
from pathlib import Path

def complete_data_pipeline():
    ai = AutonomousAISystem()
    
    # Define complex workflow
    workflow = {
        'name': 'Data Analysis Pipeline',
        'steps': [
            {
                'step': 1,
                'task': 'Create project structure for data pipeline',
                'description': 'Set up directories and initial files'
            },
            {
                'step': 2,
                'task': 'Download dataset from public API',
                'description': 'Fetch data using requests library'
            },
            {
                'step': 3,
                'task': 'Clean and validate the data',
                'description': 'Handle missing values, outliers'
            },
            {
                'step': 4,
                'task': 'Perform statistical analysis',
                'description': 'Calculate metrics and trends'
            },
            {
                'step': 5,
                'task': 'Create visualizations',
                'description': 'Generate charts and graphs'
            },
            {
                'step': 6,
                'task': 'Generate analysis report',
                'description': 'Create comprehensive report with findings'
            },
            {
                'step': 7,
                'task': 'Package results for distribution',
                'description': 'Create distributable archive'
            }
        ]
    }
    
    print(f"=== {workflow['name']} ===\n")
    
    results = []
    for step_info in workflow['steps']:
        step = step_info['step']
        task = step_info['task']
        desc = step_info['description']
        
        print(f"Step {step}: {task}")
        print(f"Description: {desc}")
        
        # Execute step
        result = ai.execute_task(task)
        results.append(result)
        
        if result['success']:
            print(f"✓ Step {step} completed\n")
        else:
            print(f"✗ Step {step} failed: {result['error']}\n")
            break  # Stop workflow on failure
    
    # Workflow summary
    successful_steps = sum(1 for r in results if r['success'])
    print(f"\n=== Workflow Complete ===")
    print(f"Steps completed: {successful_steps}/{len(workflow['steps'])}")
    
    if successful_steps == len(workflow['steps']):
        print("✓ All steps successful!")
        
        # Final report task
        final_task = "Create executive summary of the entire pipeline"
        summary = ai.execute_task(final_task)
        print(f"\nExecutive summary: {summary}")

if __name__ == "__main__":
    complete_data_pipeline()
```

## Advanced Usage Patterns

### Pattern 1: Task Chaining

```python
def task_chaining():
    ai = AutonomousAISystem()
    
    # Chain related tasks
    tasks = [
        "Create a Flask web application",
        "Add user authentication to the Flask app",
        "Add database integration",
        "Create API endpoints",
        "Add comprehensive tests"
    ]
    
    context = None
    for task in tasks:
        # Each task builds on previous
        if context:
            task = f"{task} (building on previous work at {context})"
        
        result = ai.execute_task(task)
        context = result.get('output')
```

### Pattern 2: Parallel Task Execution

```python
from concurrent.futures import ThreadPoolExecutor

def parallel_tasks():
    ai = AutonomousAISystem()
    
    tasks = [
        "Analyze log files for errors",
        "Check system resource usage",
        "Scan for security vulnerabilities",
        "Update software packages"
    ]
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(ai.execute_task, task) for task in tasks]
        results = [f.result() for f in futures]
    
    return results
```

### Pattern 3: Conditional Execution

```python
def conditional_execution():
    ai = AutonomousAISystem()
    
    # Initial task
    result = ai.execute_task("Check if database is running")
    
    if result['success']:
        # Database is running - proceed with queries
        ai.execute_task("Run database optimization")
    else:
        # Database not running - start it first
        ai.execute_task("Start database service")
        ai.execute_task("Run database optimization")
```

### Pattern 4: Error Recovery

```python
def error_recovery():
    ai = AutonomousAISystem()
    
    task = "Process large dataset"
    max_retries = 3
    
    for attempt in range(max_retries):
        result = ai.execute_task(task)
        
        if result['success']:
            break
        else:
            print(f"Attempt {attempt + 1} failed: {result['error']}")
            
            # Modify approach based on error
            if "memory" in str(result['error']).lower():
                task = "Process large dataset in smaller chunks"
            elif "timeout" in str(result['error']).lower():
                task = "Process large dataset with increased timeout"
```

## Integration Examples

### Integration with Web Framework

```python
from flask import Flask, request, jsonify
from autonomous_ai_system import AutonomousAISystem

app = Flask(__name__)
ai = AutonomousAISystem()

@app.route('/execute', methods=['POST'])
def execute_task():
    data = request.json
    task = data.get('task')
    
    result = ai.execute_task(task)
    return jsonify(result)

@app.route('/status', methods=['GET'])
def get_status():
    status = ai.get_system_status()
    return jsonify(status)

if __name__ == '__main__':
    app.run(port=5000)
```

### Integration with CLI

```python
import click
from autonomous_ai_system import AutonomousAISystem

@click.group()
def cli():
    """Autonomous AI System CLI"""
    pass

@cli.command()
@click.argument('task')
def execute(task):
    """Execute a task"""
    ai = AutonomousAISystem()
    result = ai.execute_task(task)
    click.echo(f"Result: {result}")

@cli.command()
def status():
    """Show system status"""
    ai = AutonomousAISystem()
    status = ai.get_system_status()
    click.echo(status)

if __name__ == '__main__':
    cli()
```

## Best Practices

1. **Start Simple**: Begin with basic tasks before attempting complex workflows
2. **Monitor Logs**: Always check logs for detailed execution information
3. **Use Backups**: Especially when self-modification is enabled
4. **Test in Isolation**: Try new tasks in a test environment first
5. **Provide Clear Instructions**: More specific task descriptions yield better results
6. **Leverage Learning**: Let the system learn from repeated similar tasks
7. **Resource Management**: Monitor system resources for long-running tasks

## Next Steps

After trying these examples:
1. Experiment with your own tasks
2. Combine multiple capabilities
3. Build custom workflows
4. Integrate with your existing systems
5. Contribute improvements back to the system