"""
Bootstrap Data Generator and Trainer.

Generates synthetic (task, plan) training pairs from templates,
trains the tokenizer on a seed corpus, and runs initial model training.
"""

import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import BrainConfig, SPECIAL_TOKENS, TASK_TYPE_TOKENS
from .tokenizer import BPETokenizer
from .model import AutoLearnBrain
from .trainer import BootstrapTrainer, IncrementalTrainer, TrainingExample
from .utils import get_device, save_checkpoint

logger = logging.getLogger(__name__)


# --- Seed Corpus for Tokenizer Training ---

TASK_DESCRIPTIONS = [
    # Programming
    "Create a Python web application with Flask",
    "Build a REST API using FastAPI with authentication",
    "Create a command-line tool for file processing",
    "Write a Python script to automate data cleaning",
    "Build a web scraper for product prices",
    "Create a Django project with user registration",
    "Write a JavaScript Express.js server",
    "Build a React component for user dashboard",
    "Create a Bash script for system backup",
    "Write a Go backend service for file storage",
    "Develop a Python package for data validation",
    "Build a real-time chat application with WebSocket",
    "Create a machine learning pipeline for classification",
    "Write an ETL script for database migration",
    "Build a microservice architecture with Docker",
    "Create a Python library for API integration",
    "Write automated tests for the authentication module",
    "Build a monitoring dashboard with Grafana integration",
    "Create a CI/CD pipeline configuration",
    "Write a database schema migration script",
    # Data Analysis
    "Analyze sales data from last quarter and create visualizations",
    "Process CSV file and generate statistical report",
    "Create data visualization of user engagement metrics",
    "Build a data pipeline for real-time analytics",
    "Analyze log files for error patterns",
    "Generate a correlation matrix from the dataset",
    "Create interactive charts for the quarterly report",
    "Process JSON data and extract key metrics",
    "Build a predictive model from historical data",
    "Analyze website traffic patterns",
    # File Operations
    "Organize downloads folder by file type",
    "Create project directory structure for web app",
    "Sort and rename image files by date",
    "Clean up temporary files from the system",
    "Backup configuration files to external drive",
    "Search for all Python files containing 'import flask'",
    "Create a file archive of the project",
    "Move log files older than 30 days to archive",
    "Organize music files by artist and album",
    "Create symbolic links for shared libraries",
    # System Commands
    "Check disk usage and free space",
    "List all running processes sorted by memory",
    "Monitor network connections in real time",
    "Check system uptime and load average",
    "Find and kill zombie processes",
    "Update all installed packages",
    "Configure firewall rules for the web server",
    "Check SSL certificate expiration dates",
    "Monitor CPU temperature and fan speed",
    "Set up cron job for daily backup",
    # Installation
    "Install numpy and pandas for data analysis",
    "Set up virtual environment with project dependencies",
    "Install Docker and Docker Compose",
    "Add pytest and coverage to development dependencies",
    "Install and configure PostgreSQL database",
    "Set up Node.js and npm packages",
    "Install machine learning libraries (tensorflow, scikit-learn)",
    "Add linting tools (black, flake8, mypy)",
    # Hardware
    "Record audio from microphone for 10 seconds",
    "Capture photo from webcam",
    "Take a screenshot of the current screen",
    "Record audio and save as WAV file",
    "Capture video from camera for 5 seconds",
    # Self-modification
    "Analyze your own code for performance improvements",
    "Add caching to frequently used methods",
    "Improve error handling in the execution engine",
    "Add logging to all public methods",
    "Optimize the file search algorithm",
    # Search
    "Find all configuration files in the project",
    "Search for functions that handle authentication",
    "Locate all TODO comments in the codebase",
    "Find files modified in the last 24 hours",
    "Search for unused imports across the project",
]

# --- Structured Action Plan Templates ---

PLAN_TEMPLATES = {
    "create_project_python": {
        "intent": "programming",
        "language": "python",
        "steps": [
            ("create_dir", 'path="{name}" description="Create project directory"'),
            ("create_dir", 'path="{name}/src" description="Create source directory"'),
            ("create_dir", 'path="{name}/tests" description="Create tests directory"'),
            ("create_file", 'path="{name}/requirements.txt" template="requirements"'),
            ("create_file", 'path="{name}/src/__init__.py" template="init"'),
            ("create_file", 'path="{name}/src/main.py" template="main"'),
            ("create_file", 'path="{name}/tests/test_main.py" template="test"'),
            ("create_file", 'path="{name}/README.md" template="readme"'),
        ],
    },
    "create_flask_app": {
        "intent": "programming",
        "language": "python",
        "steps": [
            ("create_dir", 'path="{name}" description="Create Flask project"'),
            ("create_dir", 'path="{name}/static" description="Static files"'),
            ("create_dir", 'path="{name}/templates" description="HTML templates"'),
            ("create_dir", 'path="{name}/tests" description="Tests"'),
            ("create_file", 'path="{name}/app.py" template="flask_app"'),
            ("create_file", 'path="{name}/requirements.txt" template="flask_requirements"'),
            ("create_file", 'path="{name}/tests/test_app.py" template="pytest_suite"'),
            ("create_file", 'path="{name}/README.md" template="readme"'),
            ("create_file", 'path="{name}/Dockerfile" template="dockerfile"'),
        ],
    },
    "create_fastapi_app": {
        "intent": "programming",
        "language": "python",
        "steps": [
            ("create_dir", 'path="{name}" description="Create FastAPI project"'),
            ("create_dir", 'path="{name}/app" description="Application package"'),
            ("create_dir", 'path="{name}/tests" description="Tests"'),
            ("create_file", 'path="{name}/app/__init__.py" template="init"'),
            ("create_file", 'path="{name}/app/main.py" template="fastapi_app"'),
            ("create_file", 'path="{name}/app/models.py" template="pydantic_models"'),
            ("create_file", 'path="{name}/requirements.txt" template="fastapi_requirements"'),
            ("create_file", 'path="{name}/tests/test_api.py" template="pytest_suite"'),
            ("create_file", 'path="{name}/Dockerfile" template="dockerfile"'),
        ],
    },
    "data_analysis": {
        "intent": "data_analysis",
        "language": "python",
        "steps": [
            ("create_dir", 'path="{name}" description="Create analysis project"'),
            ("create_dir", 'path="{name}/data" description="Data directory"'),
            ("create_dir", 'path="{name}/output" description="Output directory"'),
            ("create_file", 'path="{name}/analyze.py" template="data_analysis"'),
            ("create_file", 'path="{name}/requirements.txt" template="data_requirements"'),
            ("execute", 'cmd="python {name}/analyze.py" description="Run analysis"'),
        ],
    },
    "web_scraper": {
        "intent": "programming",
        "language": "python",
        "steps": [
            ("install", 'package="beautifulsoup4" description="Install scraping lib"'),
            ("install", 'package="requests" description="Install HTTP lib"'),
            ("create_dir", 'path="{name}" description="Create scraper project"'),
            ("create_file", 'path="{name}/scraper.py" template="web_scraper"'),
            ("create_file", 'path="{name}/requirements.txt" template="scraper_requirements"'),
        ],
    },
    "cli_tool": {
        "intent": "programming",
        "language": "python",
        "steps": [
            ("create_dir", 'path="{name}" description="Create CLI project"'),
            ("create_file", 'path="{name}/cli.py" template="cli_tool"'),
            ("create_file", 'path="{name}/requirements.txt" template="cli_requirements"'),
            ("create_file", 'path="{name}/setup.py" template="setup"'),
        ],
    },
    "system_info": {
        "intent": "system_command",
        "language": "bash",
        "steps": [
            ("execute", 'cmd="df -h" description="Check disk usage"'),
            ("execute", 'cmd="free -h" description="Check memory"'),
            ("execute", 'cmd="ps aux --sort=-%mem" description="Top processes"'),
        ],
    },
    "install_package": {
        "intent": "install",
        "language": "python",
        "steps": [
            ("execute", 'cmd="pip install {package}" description="Install package"'),
        ],
    },
    "organize_files": {
        "intent": "file_operation",
        "language": "python",
        "steps": [
            ("create_file", 'path="organizer.py" template="file_organizer"'),
            ("execute", 'cmd="python organizer.py" description="Run organizer"'),
        ],
    },
    "record_audio": {
        "intent": "hardware_interaction",
        "language": "python",
        "steps": [
            ("hardware", 'action="record_audio" duration="5" description="Record from microphone"'),
        ],
    },
    "self_inspect": {
        "intent": "self_modification",
        "language": "python",
        "steps": [
            ("self_inspect", 'description="Introspect own capabilities"'),
        ],
    },
}


def generate_seed_corpus() -> str:
    """
    Generate the seed corpus for tokenizer training.

    Combines:
    1. Task descriptions
    2. Structured plan templates
    3. Code snippets
    4. Common shell commands
    """
    corpus_parts = []

    # Task descriptions (repeated with variations)
    for desc in TASK_DESCRIPTIONS:
        corpus_parts.append(desc)
        # Add variations
        corpus_parts.append(f"Please {desc.lower()}")
        corpus_parts.append(f"I need to {desc.lower()}")
        corpus_parts.append(f"Help me {desc.lower()}")

    # Structured plans
    for name, template in PLAN_TEMPLATES.items():
        plan_text = _render_plan_template(template, name="myproject")
        corpus_parts.append(plan_text)

    # Code snippets
    corpus_parts.extend(_get_code_snippets())

    # Shell commands
    corpus_parts.extend(_get_shell_commands())

    # Special tokens (so the tokenizer learns them as atomic units)
    for token in SPECIAL_TOKENS:
        corpus_parts.append(token)
        corpus_parts.append(f"This is {token} a test")

    return "\n".join(corpus_parts)


def generate_training_pairs(
    config: BrainConfig,
    tokenizer: BPETokenizer,
    n_pairs: int = 5000,
) -> List[TrainingExample]:
    """
    Generate synthetic (task, plan) training pairs.

    Each pair consists of:
    - src_tokens: tokenized task description (with memory context)
    - tgt_tokens: tokenized structured action plan
    - task_type_id: integer task type
    """
    examples = []
    task_type_to_id = {
        "programming": 2,
        "data_analysis": 3,
        "file_operation": 0,
        "system_command": 1,
        "hardware_interaction": 4,
        "self_modification": 5,
        "install": 9,
        "search": 8,
    }

    # Generate pairs from templates
    template_names = list(PLAN_TEMPLATES.keys())
    descriptions = list(TASK_DESCRIPTIONS)

    for i in range(n_pairs):
        # Pick a template
        template_name = random.choice(template_names)
        template = PLAN_TEMPLATES[template_name]

        # Pick or generate a task description
        if i < len(descriptions):
            desc = descriptions[i % len(descriptions)]
        else:
            desc = _generate_variation(random.choice(descriptions))

        # Generate project name
        name = _generate_project_name()

        # Create source (task input)
        task_type = template["intent"]
        task_type_token = TASK_TYPE_TOKENS.get(task_type, "[T:PROGRAM]")
        src_text = f"[TASK] {task_type_token} {desc} [/TASK]"

        # Create target (action plan)
        tgt_text = _render_plan_template(template, name=name)
        tgt_text = f"[BOS] {tgt_text} [EOS]"

        # Tokenize
        src_tokens = tokenizer.encode(src_text)
        tgt_tokens = tokenizer.encode(tgt_text)

        # Skip if too long
        if (
            len(src_tokens) > config.max_seq_len
            or len(tgt_tokens) > config.max_seq_len
        ):
            continue

        task_type_id = task_type_to_id.get(task_type, 2)

        examples.append(
            TrainingExample(
                src_tokens=src_tokens,
                tgt_tokens=tgt_tokens,
                task_type_id=task_type_id,
                reward=1.0,
            )
        )

    logger.info(f"Generated {len(examples)} training pairs")
    return examples


def run_bootstrap(config: BrainConfig = None):
    """
    Run the complete bootstrap process:
    1. Generate seed corpus
    2. Train tokenizer
    3. Generate training pairs
    4. Train model
    5. Initialize EWC
    """
    if config is None:
        config = BrainConfig()

    device = get_device(config)
    logger.info(f"Bootstrap starting on device: {device}")

    # Step 1: Generate seed corpus and train tokenizer
    logger.info("Step 1: Training tokenizer...")
    corpus_text = generate_seed_corpus()
    corpus_lines = corpus_text.split("\n")

    tokenizer = BPETokenizer(config)
    tokenizer.train(corpus_lines)
    tokenizer.save()
    logger.info(f"Tokenizer trained: {tokenizer.current_vocab_size} tokens")

    # Step 2: Generate training pairs
    logger.info("Step 2: Generating training data...")
    examples = generate_training_pairs(config, tokenizer, n_pairs=5000)

    # Step 3: Create and train model
    logger.info("Step 3: Training model...")
    brain = AutoLearnBrain(config)
    brain = brain.to(device)

    bootstrap_trainer = BootstrapTrainer(config)
    metrics = bootstrap_trainer.train(brain, examples, tokenizer, device)

    logger.info(
        f"Bootstrap training complete: "
        f"final_loss={metrics['epoch_losses'][-1]:.4f}"
    )

    # Step 4: Initialize EWC
    logger.info("Step 4: Initializing EWC...")
    incremental_trainer = IncrementalTrainer(config)
    incremental_trainer.initialize_ewc(brain, examples, tokenizer, device)

    logger.info("Bootstrap complete! System is ready for use.")

    return brain, tokenizer, incremental_trainer


# --- Helper Functions ---

def _render_plan_template(template: Dict, **kwargs) -> str:
    """Render a plan template into structured text."""
    parts = ["[PLAN]"]
    parts.append(f"[INTENT] {template['intent']} [/INTENT]")
    parts.append(f"[LANG] {template['language']} [/LANG]")
    parts.append("[STEPS]")

    for action_type, params in template["steps"]:
        # Substitute kwargs into params
        rendered_params = params
        for k, v in kwargs.items():
            rendered_params = rendered_params.replace(f"{{{k}}}", v)
        parts.append(f"[STEP] {action_type} {rendered_params} [/STEP]")

    parts.append("[/STEPS]")
    parts.append("[/PLAN]")
    return " ".join(parts)


def _generate_variation(text: str) -> str:
    """Generate a variation of a task description."""
    prefixes = [
        "", "Please ", "I want to ", "Help me ", "Can you ",
        "I need to ", "Let's ", "Go ahead and ", "Time to ",
    ]
    suffixes = [
        "", " quickly", " efficiently", " with best practices",
        " following standard patterns", " with proper error handling",
    ]
    return random.choice(prefixes) + text.lower() + random.choice(suffixes)


def _generate_project_name() -> str:
    """Generate a random project name."""
    adjectives = [
        "awesome", "cool", "super", "fast", "smart", "quick",
        "auto", "data", "web", "cloud", "micro", "mini",
    ]
    nouns = [
        "project", "app", "tool", "service", "bot", "engine",
        "analyzer", "scraper", "builder", "manager", "tracker",
    ]
    return f"{random.choice(adjectives)}_{random.choice(nouns)}"


def _get_code_snippets() -> List[str]:
    """Return common code snippets for tokenizer training."""
    return [
        "import os\nimport sys\nfrom pathlib import Path",
        "from flask import Flask, render_template, request, jsonify",
        "from fastapi import FastAPI, HTTPException, Depends",
        "import pandas as pd\nimport numpy as np\nimport matplotlib.pyplot as plt",
        "import requests\nfrom bs4 import BeautifulSoup",
        "import json\nimport csv\nimport sqlite3",
        "import logging\nlogger = logging.getLogger(__name__)",
        "def main():\n    pass\n\nif __name__ == '__main__':\n    main()",
        "class Config:\n    DEBUG = True\n    SECRET_KEY = 'secret'",
        "@app.route('/')\ndef index():\n    return render_template('index.html')",
        "app = FastAPI(title='API', version='1.0.0')",
        "df = pd.read_csv('data.csv')\nprint(df.describe())",
        "response = requests.get(url)\nsoup = BeautifulSoup(response.text, 'html.parser')",
        "conn = sqlite3.connect('database.db')\ncursor = conn.cursor()",
        "import pytest\n\ndef test_example():\n    assert True",
        "import click\n\n@click.command()\ndef cli():\n    pass",
        "FROM python:3.11-slim\nWORKDIR /app\nCOPY . .\nRUN pip install -r requirements.txt",
        "subprocess.run(['ls', '-la'], capture_output=True, text=True)",
        "with open('file.txt', 'r') as f:\n    content = f.read()",
        "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F",
    ]


def _get_shell_commands() -> List[str]:
    """Return common shell commands for tokenizer training."""
    return [
        "ls -la", "cd /home", "mkdir -p project/src",
        "pip install flask", "pip install -r requirements.txt",
        "python -m pytest tests/", "python app.py",
        "git init", "git add .", "git commit -m 'Initial commit'",
        "docker build -t app .", "docker run -p 8080:8080 app",
        "curl -X GET http://localhost:8080/api",
        "grep -r 'import' --include='*.py'",
        "find . -name '*.py' -type f",
        "chmod +x script.sh", "cat /etc/os-release",
        "df -h", "free -h", "ps aux | head -20",
        "tar -czf backup.tar.gz project/",
        "ssh user@host", "scp file.txt user@host:/path/",
    ]
