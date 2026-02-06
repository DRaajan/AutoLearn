"""
Autonomous AI System (Professional Baseline)
============================================
Compact, production-style scaffolding for an autonomous assistant with:
- safer command execution
- stronger task parsing and mapping
- structured project generation
- explicit capability introspection

This module favors deterministic behavior over hype claims.
"""

from __future__ import annotations

import ast
import json
import logging
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


_WORD_RE = re.compile(r"[a-z0-9_]+")


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(_normalize_text(text))


def _contains_term(normalized_text: str, tokens: set[str], term: str) -> bool:
    normalized_term = _normalize_text(term)
    if " " in normalized_term:
        pattern = rf"(?<!\w){re.escape(normalized_term)}(?!\w)"
        return re.search(pattern, normalized_text) is not None
    return normalized_term in tokens


# ============================================================================
# CONFIGURATION AND CONSTANTS
# ============================================================================


@dataclass
class SystemConfig:
    """Central configuration for the autonomous AI system."""

    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent)
    workspace_dir: Path = field(default_factory=lambda: Path.home() / "ai_workspace")
    code_backup_dir: Path = field(default_factory=lambda: Path.home() / "ai_code_backup")

    # Hardware access flags (default off until explicitly needed)
    enable_microphone: bool = False
    enable_speaker: bool = False
    enable_camera: bool = False
    enable_screen: bool = False

    # System access levels
    file_system_access: bool = True
    command_execution: bool = True
    self_modification: bool = False

    # Runtime limits
    command_timeout_seconds: int = 20
    max_search_results: int = 200
    log_level: str = "INFO"

    # Virtual embodiment
    virtual_position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    virtual_orientation: Tuple[float, float, float] = (0.0, 0.0, 0.0)


class TaskType(Enum):
    """Categories of tasks the AI can perform."""

    FILE_OPERATION = "file_operation"
    SYSTEM_COMMAND = "system_command"
    PROGRAMMING = "programming"
    DATA_ANALYSIS = "data_analysis"
    HARDWARE_INTERACTION = "hardware_interaction"
    SELF_MODIFICATION = "self_modification"
    LEARNING = "learning"
    COMMUNICATION = "communication"
    UNKNOWN = "unknown"


@dataclass
class TaskMapping:
    """Mapping between task types and required programs/languages."""

    task_keywords: List[str]
    primary_language: str
    secondary_languages: List[str]
    required_tools: List[str]
    confidence_score: float


# ============================================================================
# 1. HARDWARE ACCESS LAYER
# ============================================================================


class HardwareInterface:
    """Interface for accessing optional system hardware components."""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

    def access_microphone(self, duration: float = 5.0) -> bytes:
        """Capture audio from microphone for a fixed duration."""
        if not self.config.enable_microphone:
            raise PermissionError("Microphone access disabled")

        try:
            import pyaudio

            chunk = 1024
            rate = 44100
            channels = 1
            sample_format = pyaudio.paInt16

            client = pyaudio.PyAudio()
            stream = client.open(
                format=sample_format,
                channels=channels,
                rate=rate,
                input=True,
                frames_per_buffer=chunk,
            )

            frames: List[bytes] = []
            for _ in range(int(rate / chunk * duration)):
                frames.append(stream.read(chunk, exception_on_overflow=False))

            stream.stop_stream()
            stream.close()
            client.terminate()
            return b"".join(frames)
        except ImportError:
            self.logger.warning("pyaudio is not installed")
            return b""

    def output_speaker(self, audio_data: bytes, rate: int = 44100) -> None:
        """Play audio bytes through system speaker output."""
        if not self.config.enable_speaker:
            raise PermissionError("Speaker access disabled")

        try:
            import pyaudio

            client = pyaudio.PyAudio()
            stream = client.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=rate,
                output=True,
            )
            stream.write(audio_data)
            stream.stop_stream()
            stream.close()
            client.terminate()
        except ImportError:
            self.logger.warning("pyaudio is not installed")

    def access_camera(self, duration: float = 1.0) -> List[Any]:
        """Capture camera frames for a fixed duration."""
        if not self.config.enable_camera:
            raise PermissionError("Camera access disabled")

        try:
            import cv2

            cap = cv2.VideoCapture(0)
            frames: List[Any] = []
            started = time.time()
            while time.time() - started < duration:
                ok, frame = cap.read()
                if ok:
                    frames.append(frame)
            cap.release()
            return frames
        except ImportError:
            self.logger.warning("opencv-python is not installed")
            return []

    def capture_screen(self) -> Any:
        """Capture current screen image."""
        if not self.config.enable_screen:
            raise PermissionError("Screen access disabled")

        try:
            import pyautogui

            return pyautogui.screenshot()
        except ImportError:
            self.logger.warning("pyautogui is not installed")
            return None


# ============================================================================
# 2. FILE SYSTEM INTELLIGENCE
# ============================================================================


class FileSystemManager:
    """Autonomous file system management with task-aware scaffolding."""

    _BLUEPRINTS: Dict[str, Dict[str, Any]] = {
        "web": {
            "dirs": ["src", "tests", "docs", "static"],
            "files": {
                "README.md": "# Web Project\n\nGenerated by AutonomousAISystem.\n",
                "src/main.py": "def main() -> None:\n    print(\"web project scaffold\")\n\n\nif __name__ == \"__main__\":\n    main()\n",
            },
        },
        "data": {
            "dirs": ["data/raw", "data/processed", "notebooks", "reports", "src"],
            "files": {
                "README.md": "# Data Project\n\nGenerated by AutonomousAISystem.\n",
                "src/pipeline.py": "def run_pipeline() -> None:\n    print(\"data pipeline scaffold\")\n\n\nif __name__ == \"__main__\":\n    run_pipeline()\n",
            },
        },
        "ml": {
            "dirs": ["data", "models", "src", "tests"],
            "files": {
                "README.md": "# ML Project\n\nGenerated by AutonomousAISystem.\n",
                "src/train.py": "def train() -> None:\n    print(\"training scaffold\")\n\n\nif __name__ == \"__main__\":\n    train()\n",
            },
        },
        "automation": {
            "dirs": ["scripts", "logs", "config"],
            "files": {
                "README.md": "# Automation Project\n\nGenerated by AutonomousAISystem.\n",
                "scripts/main.py": "def run() -> None:\n    print(\"automation scaffold\")\n\n\nif __name__ == \"__main__\":\n    run()\n",
            },
        },
    }

    _TEXT_EXTENSIONS = {
        ".txt",
        ".md",
        ".py",
        ".js",
        ".ts",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".csv",
        ".html",
        ".css",
    }

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self._initialize_workspace()

    def _initialize_workspace(self) -> None:
        """Create AI workspace directory structure."""
        self.config.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.config.workspace_dir / "temp").mkdir(exist_ok=True)
        (self.config.workspace_dir / "projects").mkdir(exist_ok=True)
        (self.config.workspace_dir / "data").mkdir(exist_ok=True)
        (self.config.workspace_dir / "logs").mkdir(exist_ok=True)

    @staticmethod
    def _slugify(text: str, max_len: int = 48) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
        cleaned = cleaned.strip("_")
        return (cleaned[:max_len] or "project").rstrip("_")

    def _detect_project_kind(self, task_description: str) -> str:
        normalized = _normalize_text(task_description)
        tokens = set(_tokenize(task_description))

        scores = {
            "web": 0.0,
            "data": 0.0,
            "ml": 0.0,
            "automation": 0.0,
        }

        web_terms = ["web", "website", "frontend", "backend", "api"]
        data_terms = ["data", "analysis", "dataset", "csv", "etl", "report"]
        ml_terms = ["machine learning", "ml", "model", "train", "inference"]
        automation_terms = ["automation", "script", "cli", "cron", "batch", "organize"]

        for term in web_terms:
            if _contains_term(normalized, tokens, term):
                scores["web"] += 2.0
        for term in data_terms:
            if _contains_term(normalized, tokens, term):
                scores["data"] += 2.0
        for term in ml_terms:
            if _contains_term(normalized, tokens, term):
                scores["ml"] += 2.0
        for term in automation_terms:
            if _contains_term(normalized, tokens, term):
                scores["automation"] += 2.0

        if _contains_term(normalized, tokens, "web scraping"):
            scores["data"] += 2.0
            scores["web"] += 1.0

        if _contains_term(normalized, tokens, "cli") and _contains_term(normalized, tokens, "script"):
            scores["automation"] += 2.5

        kind, score = max(scores.items(), key=lambda item: item[1])
        return kind if score > 0 else "automation"

    def auto_create_structure(self, task_description: str) -> Path:
        """
        Create a project structure aligned to inferred task intent.

        Returns path to created structure.
        """
        if not self.config.file_system_access:
            raise PermissionError("File system access disabled")

        kind = self._detect_project_kind(task_description)
        blueprint = self._BLUEPRINTS.get(kind, self._BLUEPRINTS["automation"])

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        project_name = f"{kind}_{self._slugify(task_description)}_{timestamp}"
        project_dir = self.config.workspace_dir / "projects" / project_name
        project_dir.mkdir(parents=True, exist_ok=True)

        for rel_dir in blueprint["dirs"]:
            (project_dir / rel_dir).mkdir(parents=True, exist_ok=True)

        for rel_file, content in blueprint["files"].items():
            target = project_dir / rel_file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        self.logger.info("Created project structure at %s", project_dir)
        return project_dir

    def intelligent_read(self, filepath: Path) -> Any:
        """Read file based on extension and return parsed content."""
        if not self.config.file_system_access:
            raise PermissionError("File system access disabled")

        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        ext = filepath.suffix.lower()

        try:
            if ext == ".json":
                return json.loads(filepath.read_text(encoding="utf-8"))
            if ext in self._TEXT_EXTENSIONS:
                return filepath.read_text(encoding="utf-8", errors="replace")
            if ext in {".jpg", ".jpeg", ".png", ".gif", ".bmp"}:
                from PIL import Image

                return Image.open(filepath)
            return filepath.read_bytes()
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.logger.error("Error reading %s: %s", filepath, exc)
            return None

    def intelligent_write(self, filepath: Path, content: Any, mode: str = "auto") -> None:
        """Write content with type-aware defaults."""
        if not self.config.file_system_access:
            raise PermissionError("File system access disabled")

        filepath.parent.mkdir(parents=True, exist_ok=True)

        if mode == "json" or (mode == "auto" and isinstance(content, (dict, list))):
            filepath.write_text(json.dumps(content, indent=2), encoding="utf-8")
        elif mode == "binary" or (mode == "auto" and isinstance(content, bytes)):
            filepath.write_bytes(content)
        else:
            filepath.write_text(str(content), encoding="utf-8")

        self.logger.info("Wrote content to %s", filepath)

    def search_system_files(
        self,
        pattern: str,
        root: Optional[Path] = None,
        max_results: Optional[int] = None,
    ) -> List[Path]:
        """
        Search for files matching pattern.

        Defaults to workspace root for safer scope.
        """
        if not self.config.file_system_access:
            raise PermissionError("File system access disabled")

        if root is None:
            root = self.config.workspace_dir
        if max_results is None:
            max_results = self.config.max_search_results

        matches: List[Path] = []
        try:
            for path in root.rglob(pattern):
                if path.is_file():
                    matches.append(path)
                    if len(matches) >= max_results:
                        break
        except PermissionError:
            self.logger.warning("Permission denied while searching in %s", root)

        return matches


# ============================================================================
# 3. OPERATING SYSTEM COMMAND KNOWLEDGE BASE
# ============================================================================


class OSCommandKnowledge:
    """Cross-platform command knowledge with guarded execution."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.platform = sys.platform
        self.commands = self._build_command_database()

        self.allowed_base_commands = {
            "ls",
            "pwd",
            "whoami",
            "date",
            "echo",
            "python",
            "python3",
            "pip",
            "git",
            "find",
            "cat",
            "head",
            "tail",
            "uname",
            "df",
            "du",
            "ps",
            "top",
            "which",
        }
        self.blocked_base_commands = {
            "rm",
            "sudo",
            "shutdown",
            "reboot",
            "mkfs",
            "dd",
            "chown",
            "kill",
            "killall",
        }
        self.blocked_fragments = ("&&", "||", ";", "|", ">", "<", "$(", "`")

    def _build_command_database(self) -> Dict[str, Dict[str, Dict[str, str]]]:
        """Build compact OS command database."""
        return {
            "file_operations": {
                "linux": {
                    "list": "ls -la",
                    "copy": "cp -r {src} {dst}",
                    "move": "mv {src} {dst}",
                    "find": "find {path} -name {pattern}",
                },
                "darwin": {
                    "list": "ls -la",
                    "copy": "cp -r {src} {dst}",
                    "move": "mv {src} {dst}",
                    "find": "find {path} -name {pattern}",
                },
                "win32": {
                    "list": "dir",
                    "copy": "xcopy {src} {dst} /E /I",
                    "move": "move {src} {dst}",
                    "find": "dir {path}\\{pattern} /s",
                },
            },
            "system_info": {
                "linux": {
                    "processes": "ps aux",
                    "disk_usage": "df -h",
                    "memory": "free -h",
                },
                "darwin": {
                    "processes": "ps aux",
                    "disk_usage": "df -h",
                    "memory": "vm_stat",
                },
                "win32": {
                    "processes": "tasklist",
                    "disk_usage": "wmic logicaldisk get size,freespace,caption",
                    "memory": "systeminfo",
                },
            },
        }

    def get_command(self, category: str, operation: str, **kwargs: str) -> str:
        """Get platform-specific command with interpolated parameters."""
        try:
            template = self.commands[category][self.platform][operation]
            return template.format(**kwargs)
        except KeyError:
            self.logger.error("Command not found: %s.%s for %s", category, operation, self.platform)
            return ""

    @staticmethod
    def _to_argv(command: Sequence[str] | str) -> List[str]:
        if isinstance(command, str):
            return shlex.split(command)
        return list(command)

    def execute_command(
        self,
        command: Sequence[str] | str,
        shell: bool = False,
        timeout: int = 20,
    ) -> Tuple[str, str, int]:
        """
        Execute command with explicit guardrails.

        `shell` is accepted for API compatibility but ignored for safety.
        Returns (stdout, stderr, return_code).
        """
        _ = shell

        raw_command = command if isinstance(command, str) else " ".join(command)
        if any(fragment in raw_command for fragment in self.blocked_fragments):
            return "", "Blocked shell operators in command", 1

        argv = self._to_argv(command)
        if not argv:
            return "", "Empty command", 1

        base = Path(argv[0]).name.lower()
        if base in self.blocked_base_commands:
            return "", f"Blocked command: {base}", 1
        if base not in self.allowed_base_commands:
            return "", f"Command not in allowlist: {base}", 1

        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return completed.stdout, completed.stderr, completed.returncode
        except subprocess.TimeoutExpired:
            return "", "Command timeout", 1
        except Exception as exc:  # pragma: no cover - defensive fallback
            return "", str(exc), 1


# ============================================================================
# 4. PROGRAMMING LANGUAGE INTELLIGENCE
# ============================================================================


class ProgrammingIntelligence:
    """Language selection and template generation based on task goals."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.languages: Dict[str, Dict[str, Any]] = {
            "python": {
                "extension": ".py",
                "interpreter": "python3",
                "use_cases": ["automation", "data", "analysis", "api", "ai", "ml"],
                "strengths": "Fast iteration, ecosystem depth, productivity",
            },
            "javascript": {
                "extension": ".js",
                "interpreter": "node",
                "use_cases": ["web", "frontend", "backend", "api"],
                "strengths": "Web-native runtime and async I/O",
            },
            "bash": {
                "extension": ".sh",
                "interpreter": "bash",
                "use_cases": ["system", "devops", "automation", "scripting"],
                "strengths": "Direct shell orchestration",
            },
            "go": {
                "extension": ".go",
                "interpreter": "go run",
                "use_cases": ["backend", "systems", "concurrency", "cli"],
                "strengths": "Simple static binaries and strong concurrency",
            },
            "rust": {
                "extension": ".rs",
                "interpreter": "rustc",
                "use_cases": ["systems", "performance", "safety", "cli"],
                "strengths": "Performance with memory safety",
            },
        }

    def select_language_for_task(self, task_description: str) -> str:
        """Select best-fit language via weighted keyword scoring."""
        normalized = _normalize_text(task_description)
        tokens = set(_tokenize(task_description))
        scores = {name: 0.0 for name in self.languages}

        keyword_boosts = {
            "python": ["data", "analysis", "ml", "ai", "automation", "script", "scraping"],
            "javascript": ["web", "frontend", "browser", "node", "react"],
            "bash": ["shell", "terminal", "linux", "macos", "script"],
            "go": ["service", "backend", "concurrency", "microservice", "cli"],
            "rust": ["performance", "fast", "low level", "safe"],
        }

        for language, info in self.languages.items():
            for use_case in info["use_cases"]:
                if _contains_term(normalized, tokens, use_case):
                    scores[language] += 2.0

            for keyword in keyword_boosts.get(language, []):
                if _contains_term(normalized, tokens, keyword):
                    scores[language] += 1.5

        if _contains_term(normalized, tokens, "web scraping") or (
            "scraping" in tokens and any(t in tokens for t in ["web", "site", "website", "html"])
        ):
            scores["python"] += 4.0
            scores["javascript"] += 0.5

        if _contains_term(normalized, tokens, "data") or _contains_term(normalized, tokens, "analysis"):
            scores["python"] += 2.0

        if _contains_term(normalized, tokens, "cli") and (
            _contains_term(normalized, tokens, "script") or _contains_term(normalized, tokens, "tool")
        ):
            scores["python"] += 1.5
            scores["go"] += 1.0

        if any(_contains_term(normalized, tokens, term) for term in ["frontend", "ui", "browser"]):
            scores["javascript"] += 2.0

        if any(_contains_term(normalized, tokens, term) for term in ["compile", "high performance", "latency"]):
            scores["rust"] += 1.5
            scores["go"] += 1.0

        preference = {"python": 5, "javascript": 4, "go": 3, "rust": 2, "bash": 1}
        selected = max(scores.items(), key=lambda item: (item[1], preference.get(item[0], 0)))
        self.logger.info("Selected language %s (score %.2f)", selected[0], selected[1])
        return selected[0]

    @staticmethod
    def infer_template_category(task_description: str) -> str:
        """Infer template family from task description."""
        normalized = _normalize_text(task_description)
        tokens = set(_tokenize(task_description))

        if any(_contains_term(normalized, tokens, k) for k in ["data", "analysis", "csv", "plot", "dashboard"]):
            return "data_analysis"
        if any(_contains_term(normalized, tokens, k) for k in ["api", "server", "endpoint", "backend"]):
            return "api"
        if any(_contains_term(normalized, tokens, k) for k in ["cli", "command line", "terminal"]):
            return "cli"
        if _contains_term(normalized, tokens, "web scraping"):
            return "automation"
        return "automation"

    def generate_code_template(self, language: str, task_type: str) -> str:
        """Generate a practical starter template for language/task_type."""
        templates: Dict[str, Dict[str, str]] = {
            "python": {
                "automation": """#!/usr/bin/env python3
from pathlib import Path


def run() -> None:
    workspace = Path.cwd()
    print(f\"Running automation in {workspace}\")


if __name__ == \"__main__\":
    run()
""",
                "data_analysis": """#!/usr/bin/env python3
import pandas as pd


def main() -> None:
    df = pd.read_csv("data.csv")
    print(df.describe(include="all"))


if __name__ == "__main__":
    main()
""",
                "api": """#!/usr/bin/env python3
from fastapi import FastAPI

app = FastAPI()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
""",
                "cli": """#!/usr/bin/env python3
import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="CLI starter")
    parser.add_argument("name")
    args = parser.parse_args()
    print(f"Hello {args.name}")


if __name__ == "__main__":
    main()
""",
            },
            "javascript": {
                "automation": """#!/usr/bin/env node
function run() {
  console.log("Automation starter");
}

run();
""",
                "api": """const express = require("express");
const app = express();
const port = process.env.PORT || 3000;

app.get("/health", (_, res) => res.json({ status: "ok" }));
app.listen(port, () => console.log(`Listening on ${port}`));
""",
            },
            "bash": {
                "automation": """#!/usr/bin/env bash
set -euo pipefail

echo "Automation starter"
""",
            },
            "go": {
                "cli": """package main

import "fmt"

func main() {
    fmt.Println("CLI starter")
}
""",
            },
            "rust": {
                "cli": """fn main() {
    println!("CLI starter");
}
""",
            },
        }

        if language in templates and task_type in templates[language]:
            return templates[language][task_type]
        if language in templates and "automation" in templates[language]:
            return templates[language]["automation"]
        return "# Template not found"


# ============================================================================
# 5. TASK-TO-PROGRAM MAPPING SYSTEM
# ============================================================================


class TaskProgramMapper:
    """Map tasks to practical language/tool recommendations."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.mappings = self._build_task_mappings()

    def _build_task_mappings(self) -> List[TaskMapping]:
        return [
            TaskMapping(
                task_keywords=["web scraping", "crawl", "extract data"],
                primary_language="python",
                secondary_languages=["javascript"],
                required_tools=["requests", "beautifulsoup4", "playwright"],
                confidence_score=0.95,
            ),
            TaskMapping(
                task_keywords=["web server", "api", "backend", "rest"],
                primary_language="python",
                secondary_languages=["javascript", "go"],
                required_tools=["fastapi", "uvicorn"],
                confidence_score=0.9,
            ),
            TaskMapping(
                task_keywords=["data analysis", "statistics", "visualization"],
                primary_language="python",
                secondary_languages=["r"],
                required_tools=["pandas", "numpy", "matplotlib"],
                confidence_score=0.95,
            ),
            TaskMapping(
                task_keywords=["machine learning", "model training", "inference"],
                primary_language="python",
                secondary_languages=[],
                required_tools=["pytorch", "scikit-learn"],
                confidence_score=0.97,
            ),
            TaskMapping(
                task_keywords=["file management", "organize", "cleanup"],
                primary_language="python",
                secondary_languages=["bash"],
                required_tools=["pathlib", "shutil"],
                confidence_score=0.9,
            ),
            TaskMapping(
                task_keywords=["image processing", "computer vision"],
                primary_language="python",
                secondary_languages=[],
                required_tools=["opencv-python", "pillow"],
                confidence_score=0.92,
            ),
        ]

    def map_task_to_program(self, task_description: str) -> TaskMapping:
        """Map task description to best matching TaskMapping."""
        normalized = _normalize_text(task_description)
        task_tokens = set(_tokenize(task_description))

        best: Optional[TaskMapping] = None
        highest = 0.0

        for mapping in self.mappings:
            aggregate = 0.0
            for keyword in mapping.task_keywords:
                keyword_tokens = set(_tokenize(keyword))
                if _contains_term(normalized, task_tokens, keyword):
                    aggregate += 1.0
                elif keyword_tokens:
                    overlap = len(task_tokens & keyword_tokens) / len(keyword_tokens)
                    aggregate += overlap * 0.7

            score = (aggregate / max(1, len(mapping.task_keywords))) * mapping.confidence_score
            if score > highest:
                highest = score
                best = mapping

        if best is not None and highest >= 0.2:
            self.logger.info("Mapped task to %s (confidence %.2f)", best.primary_language, highest)
            return TaskMapping(
                task_keywords=best.task_keywords,
                primary_language=best.primary_language,
                secondary_languages=best.secondary_languages,
                required_tools=best.required_tools,
                confidence_score=round(highest, 3),
            )

        return TaskMapping(
            task_keywords=[],
            primary_language="python",
            secondary_languages=[],
            required_tools=[],
            confidence_score=0.0,
        )


# ============================================================================
# 6. SELF-AWARENESS AND SELF-MODIFICATION
# ============================================================================


class SelfAwareAI:
    """Self-awareness and constrained self-modification support."""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.source_path = Path(__file__).resolve()
        self.source_code = self._read_own_code()
        self.parsed_ast = self._parse_own_code()

    def _read_own_code(self) -> str:
        return self.source_path.read_text(encoding="utf-8", errors="replace")

    def _parse_own_code(self) -> ast.Module:
        return ast.parse(self.source_code)

    def _refresh(self) -> None:
        self.source_code = self._read_own_code()
        self.parsed_ast = self._parse_own_code()

    def introspect_capabilities(self) -> Dict[str, Any]:
        """Analyze own source for classes, methods, functions, and imports."""
        classes: List[str] = []
        methods: Dict[str, List[str]] = {}
        imports: List[str] = []
        top_functions: List[str] = []

        for node in self.parsed_ast.body:
            if isinstance(node, ast.ClassDef):
                classes.append(node.name)
                methods[node.name] = [
                    n.name
                    for n in node.body
                    if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")
                ]
            elif isinstance(node, ast.FunctionDef):
                top_functions.append(node.name)
            elif isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)

        return {
            "classes": classes,
            "functions": top_functions,
            "methods": methods,
            "imports": sorted(set(imports)),
            "source_path": str(self.source_path),
        }

    def _apply_supported_modifications(self, source: str, description: str) -> Tuple[str, List[str]]:
        """Apply narrowly-scoped safe modifications from natural language."""
        updates: List[str] = []
        desc = description.lower()
        updated = source

        level_match = re.search(r"log\s*level\s*(?:to)?\s*(debug|info|warning|error|critical)", desc)
        if level_match:
            level = level_match.group(1).upper()
            updated, count = re.subn(
                r'log_level: str = "[A-Z]+"',
                f'log_level: str = "{level}"',
                updated,
                count=1,
            )
            if count:
                updates.append(f"Set log_level to {level}")

        timeout_match = re.search(r"(?:command\s+)?timeout(?:\s+to)?\s+(\d+)", desc)
        if timeout_match:
            timeout = int(timeout_match.group(1))
            updated, count = re.subn(
                r"command_timeout_seconds: int = \d+",
                f"command_timeout_seconds: int = {timeout}",
                updated,
                count=1,
            )
            if count:
                updates.append(f"Set command_timeout_seconds to {timeout}")

        return updated, updates

    def modify_self(self, modification_description: str) -> bool:
        """
        Apply constrained self-modifications.

        If no supported direct change is detected, writes a structured improvement plan.
        """
        if not self.config.self_modification:
            self.logger.warning("Self-modification disabled")
            return False

        self.config.code_backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = self.config.code_backup_dir / f"backup_{int(time.time())}.py"
        shutil.copy2(self.source_path, backup_path)

        current = self._read_own_code()
        updated, updates = self._apply_supported_modifications(current, modification_description)

        if updates:
            self.source_path.write_text(updated, encoding="utf-8")
            self._refresh()
            self.logger.info("Applied self-modifications: %s", ", ".join(updates))
            return True

        plan_path = self.config.code_backup_dir / f"improvement_plan_{int(time.time())}.md"
        plan_path.write_text(
            "# Improvement Plan\n\n"
            f"Request: {modification_description}\n\n"
            "No direct safe codemod rule matched.\n"
            "Suggested path:\n"
            "1. Add a targeted test for requested behavior.\n"
            "2. Implement minimal code change.\n"
            "3. Re-run tests and benchmark affected flow.\n",
            encoding="utf-8",
        )
        self.logger.info("No direct codemod matched. Wrote plan at %s", plan_path)
        return True

    def replicate_to_location(self, target_path: Path) -> Path:
        """Replicate this source file to a new location."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.source_path, target_path)
        self.logger.info("Replicated to %s", target_path)
        return target_path

    def execute_replicated_self(
        self,
        replica_path: Path,
        args: Optional[List[str]] = None,
    ) -> Tuple[str, str]:
        """Execute a replicated version of this file."""
        if args is None:
            args = []

        cmd = [sys.executable, str(replica_path)] + args
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return result.stdout, result.stderr


# ============================================================================
# 7. VIRTUAL EMBODIMENT SYSTEM
# ============================================================================


class VirtualEmbodiment:
    """Simple virtual physical state model."""

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.position = list(config.virtual_position)
        self.orientation = list(config.virtual_orientation)
        self.velocity = [0.0, 0.0, 0.0]
        self.state = "idle"
        self.virtual_space = {
            "objects": [],
            "boundaries": {"x": (-100.0, 100.0), "y": (-100.0, 100.0), "z": (0.0, 100.0)},
            "time": time.time(),
        }

    def move_to(self, x: float, y: float, z: float) -> None:
        self.position = [x, y, z]
        self.state = "moving"
        self.logger.info("Moved to position %s", self.position)

    def rotate(self, roll: float, pitch: float, yaw: float) -> None:
        self.orientation = [roll, pitch, yaw]
        self.logger.info("Rotated to orientation %s", self.orientation)

    def _calculate_distance(self, other_position: List[float]) -> float:
        return sum((a - b) ** 2 for a, b in zip(self.position, other_position)) ** 0.5

    def _detect_nearby_objects(self, radius: float = 10.0) -> List[Dict[str, Any]]:
        nearby: List[Dict[str, Any]] = []
        for obj in self.virtual_space["objects"]:
            if self._calculate_distance(obj["position"]) <= radius:
                nearby.append(obj)
        return nearby

    def add_virtual_object(
        self,
        name: str,
        position: List[float],
        properties: Optional[Dict[str, Any]] = None,
    ) -> None:
        obj = {
            "name": name,
            "position": position,
            "properties": properties or {},
            "created_at": time.time(),
        }
        self.virtual_space["objects"].append(obj)

    def sense_virtual_space(self) -> Dict[str, Any]:
        return {
            "position": self.position,
            "orientation": self.orientation,
            "nearby_objects": self._detect_nearby_objects(),
            "state": self.state,
        }


# ============================================================================
# 8. AUTONOMOUS EXECUTION ENGINE
# ============================================================================


class AutonomousExecutor:
    """Parse natural language tasks and execute action pathways."""

    def __init__(
        self,
        config: SystemConfig,
        hardware: HardwareInterface,
        self_aware: Optional[SelfAwareAI] = None,
    ):
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.hardware = hardware
        self.self_aware = self_aware
        self.os_commands = OSCommandKnowledge()
        self.file_manager = FileSystemManager(config)
        self.prog_intel = ProgrammingIntelligence()
        self.task_mapper = TaskProgramMapper()

        self._task_keywords: Dict[TaskType, Dict[str, float]] = {
            TaskType.FILE_OPERATION: {
                "file": 2.0,
                "folder": 2.0,
                "directory": 2.0,
                "create": 1.0,
                "write": 1.2,
                "read": 1.2,
                "search": 1.5,
                "organize": 1.5,
            },
            TaskType.PROGRAMMING: {
                "code": 2.2,
                "script": 2.0,
                "function": 1.8,
                "class": 1.8,
                "project": 1.2,
                "implement": 1.5,
            },
            TaskType.DATA_ANALYSIS: {
                "data": 2.2,
                "analyze": 2.0,
                "analysis": 2.0,
                "csv": 1.6,
                "plot": 1.4,
                "statistics": 1.4,
            },
            TaskType.SYSTEM_COMMAND: {
                "run": 2.0,
                "execute": 2.0,
                "command": 1.8,
                "terminal": 1.3,
                "shell": 1.3,
            },
            TaskType.HARDWARE_INTERACTION: {
                "camera": 2.0,
                "microphone": 2.0,
                "speaker": 2.0,
                "screen": 2.0,
                "record": 1.5,
                "capture": 1.5,
            },
            TaskType.SELF_MODIFICATION: {
                "modify yourself": 3.0,
                "improve yourself": 3.0,
                "self modify": 3.0,
                "change your code": 2.5,
            },
        }

        self.task_outcomes: Dict[str, Dict[str, int]] = {
            task_type.value: {"success": 0, "failure": 0}
            for task_type in TaskType
            if task_type != TaskType.UNKNOWN
        }

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", text.strip().lower())

    def _extract_entities(self, task: str) -> Dict[str, List[str]]:
        quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', task)
        phrases = [a or b for a, b in quoted if (a or b)]

        paths = re.findall(r"(?:~?/|\./|\.\./)?[\w\-.\/]+\.[\w\-]+", task)
        return {
            "quoted_phrases": phrases,
            "paths": paths,
        }

    def parse_natural_language_task(self, task: str) -> Dict[str, Any]:
        """Parse natural language task into typed intent and metadata."""
        normalized = self._normalize_text(task)
        tokens = set(re.findall(r"[a-zA-Z0-9_]+", normalized))

        scores: Dict[TaskType, float] = {task_type: 0.0 for task_type in TaskType}

        for task_type, keyword_weights in self._task_keywords.items():
            for keyword, weight in keyword_weights.items():
                if " " in keyword:
                    if keyword in normalized:
                        scores[task_type] += weight
                elif keyword in tokens:
                    scores[task_type] += weight

        # Command-shaped inputs like "ls -la" should classify as SYSTEM_COMMAND.
        first_token = normalized.split(" ", 1)[0] if normalized else ""
        if first_token in self.os_commands.allowed_base_commands:
            scores[TaskType.SYSTEM_COMMAND] += 2.5

        best_type = TaskType.UNKNOWN
        best_score = 0.0
        for task_type, score in scores.items():
            if score > best_score:
                best_type = task_type
                best_score = score

        total = sum(scores.values())
        confidence = round((best_score / total), 3) if total > 0 else 0.0

        if "create" in tokens or "build" in tokens or "generate" in tokens:
            intent = "create"
        elif "analyze" in tokens or "inspect" in tokens:
            intent = "analyze"
        elif "run" in tokens or "execute" in tokens:
            intent = "execute"
        else:
            intent = "assist"

        return {
            "original_task": task,
            "task_type": best_type,
            "confidence": confidence,
            "keywords": sorted(tokens),
            "intent": intent,
            "entities": self._extract_entities(task),
        }

    @staticmethod
    def _extract_command_candidate(task: str) -> str:
        backtick_match = re.search(r"`([^`]+)`", task)
        if backtick_match:
            return backtick_match.group(1).strip()

        lowered = task.strip().lower()
        if lowered.startswith("run "):
            return task.strip()[4:].strip()
        if lowered.startswith("execute "):
            return task.strip()[8:].strip()

        return task.strip()

    def _record_outcome(self, task_type: TaskType, success: bool) -> None:
        key = task_type.value if task_type in TaskType else TaskType.UNKNOWN.value
        bucket = self.task_outcomes.setdefault(key, {"success": 0, "failure": 0})
        bucket["success" if success else "failure"] += 1

    def autonomous_execute(self, task: str) -> Dict[str, Any]:
        """Execute a task based on parsed task type and confidence."""
        parsed = self.parse_natural_language_task(task)
        task_type: TaskType = parsed["task_type"]

        self.logger.info(
            "Autonomous execution: %s | task_type=%s | confidence=%.3f",
            task,
            task_type.value,
            parsed["confidence"],
        )

        result: Dict[str, Any] = {
            "task": task,
            "parsed": {
                "task_type": task_type.value,
                "confidence": parsed["confidence"],
                "intent": parsed["intent"],
            },
            "success": False,
            "output": None,
            "error": None,
        }

        try:
            if task_type == TaskType.FILE_OPERATION:
                project_dir = self.file_manager.auto_create_structure(task)
                result["output"] = {
                    "project_dir": str(project_dir),
                    "mode": "structured_scaffold",
                }
                result["success"] = True

            elif task_type in (TaskType.PROGRAMMING, TaskType.DATA_ANALYSIS):
                mapping = self.task_mapper.map_task_to_program(task)
                language = self.prog_intel.select_language_for_task(task)

                # Prefer mapper-selected language only when mapping confidence is non-trivial.
                if mapping.confidence_score >= 0.3 and mapping.primary_language:
                    language = mapping.primary_language

                template_type = self.prog_intel.infer_template_category(task)
                template = self.prog_intel.generate_code_template(language, template_type)

                project_dir = self.file_manager.auto_create_structure(task)
                extension = self.prog_intel.languages.get(language, {}).get("extension", ".txt")
                starter_file = project_dir / f"starter{extension}"
                self.file_manager.intelligent_write(starter_file, template, mode="text")

                result["output"] = {
                    "language": language,
                    "template_type": template_type,
                    "tools": mapping.required_tools,
                    "mapping_confidence": mapping.confidence_score,
                    "starter_file": str(starter_file),
                }
                result["success"] = True

            elif task_type == TaskType.SYSTEM_COMMAND:
                if not self.config.command_execution:
                    raise PermissionError("Command execution disabled")

                command = self._extract_command_candidate(task)
                stdout, stderr, code = self.os_commands.execute_command(
                    command,
                    shell=False,
                    timeout=self.config.command_timeout_seconds,
                )
                result["output"] = {
                    "command": command,
                    "stdout": stdout.strip(),
                    "stderr": stderr.strip(),
                    "return_code": code,
                }
                result["success"] = code == 0

            elif task_type == TaskType.HARDWARE_INTERACTION:
                outputs: Dict[str, Any] = {}
                lowered = task.lower()

                if "screen" in lowered or "screenshot" in lowered:
                    screenshot = self.hardware.capture_screen()
                    outputs["screen_captured"] = screenshot is not None
                if "camera" in lowered:
                    frames = self.hardware.access_camera(duration=1.0)
                    outputs["camera_frames"] = len(frames)
                if "microphone" in lowered or "record" in lowered:
                    audio = self.hardware.access_microphone(duration=2.0)
                    outputs["audio_bytes"] = len(audio)

                if not outputs:
                    outputs["note"] = "No specific hardware target found in request"

                result["output"] = outputs
                result["success"] = True

            elif task_type == TaskType.SELF_MODIFICATION:
                if self.self_aware is None:
                    raise RuntimeError("Self-awareness module unavailable")

                changed = self.self_aware.modify_self(task)
                result["output"] = {"self_modification_applied": changed}
                result["success"] = changed

            else:
                # Unknown/communication requests still return structured guidance.
                result["output"] = {
                    "message": "Task understood as conversational or underspecified.",
                    "suggestion": "Add action verbs and concrete targets, e.g., 'create data project for churn analysis'.",
                }
                result["success"] = True

        except Exception as exc:
            result["error"] = str(exc)
            self.logger.error("Execution error: %s", exc)

        self._record_outcome(task_type, result["success"])
        return result


# ============================================================================
# 9. MAIN AUTONOMOUS AI SYSTEM
# ============================================================================


class AutonomousAISystem:
    """Main autonomous AI system integrating all components."""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or SystemConfig()
        self._setup_logging()

        self.hardware = HardwareInterface(self.config)
        self.file_system = FileSystemManager(self.config)
        self.os_knowledge = OSCommandKnowledge()
        self.programming = ProgrammingIntelligence()
        self.task_mapper = TaskProgramMapper()
        self.self_aware = SelfAwareAI(self.config)
        self.embodiment = VirtualEmbodiment(self.config)
        self.executor = AutonomousExecutor(
            config=self.config,
            hardware=self.hardware,
            self_aware=self.self_aware,
        )

        self.running = False
        self.task_history: List[Dict[str, Any]] = []

        self.logger.info("Autonomous AI System initialized")

    def _setup_logging(self) -> None:
        log_dir = self.config.workspace_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(
            level=getattr(logging, self.config.log_level.upper(), logging.INFO),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_dir / "ai_system.log"),
                logging.StreamHandler(),
            ],
        )
        self.logger = logging.getLogger(__name__)

    def execute_task(self, task_description: str, mode: str = "auto") -> Dict[str, Any]:
        """Execute a task and record outcome in history."""
        started = time.time()
        result = self.executor.autonomous_execute(task_description)

        self.task_history.append(
            {
                "task": task_description,
                "timestamp": started,
                "duration": time.time() - started,
                "mode": mode,
                "result": result,
            }
        )
        return result

    def get_system_status(self) -> Dict[str, Any]:
        """Get system status and current capability snapshot."""
        capabilities = self.self_aware.introspect_capabilities()
        return {
            "hardware": {
                "microphone": self.config.enable_microphone,
                "speaker": self.config.enable_speaker,
                "camera": self.config.enable_camera,
                "screen": self.config.enable_screen,
            },
            "security": {
                "file_system_access": self.config.file_system_access,
                "command_execution": self.config.command_execution,
                "self_modification": self.config.self_modification,
            },
            "capabilities": capabilities,
            "virtual_state": self.embodiment.sense_virtual_space(),
            "task_count": len(self.task_history),
            "workspace": str(self.config.workspace_dir),
            "task_outcomes": self.executor.task_outcomes,
        }

    def interactive_mode(self) -> None:
        """Run interactive text mode."""
        self.running = True
        print("=== Autonomous AI System - Interactive Mode ===")
        print("Commands: 'task <description>', 'status', 'quit'")

        while self.running:
            try:
                user_input = input("\n> ").strip()
                if not user_input:
                    continue

                if user_input.lower() == "quit":
                    self.running = False
                    print("Shutting down...")
                elif user_input.lower() == "status":
                    print(json.dumps(self.get_system_status(), indent=2))
                elif user_input.lower().startswith("task "):
                    task = user_input[5:].strip()
                    print(json.dumps(self.execute_task(task), indent=2))
                else:
                    print(json.dumps(self.execute_task(user_input), indent=2))

            except KeyboardInterrupt:
                self.running = False
                print("\nShutting down...")
            except Exception as exc:
                self.logger.error("Error in interactive mode: %s", exc)


# ============================================================================
# 10. EXAMPLE USAGE
# ============================================================================


def demonstrate_system() -> None:
    """Run a compact demonstration of core capabilities."""
    print("=" * 70)
    print("AUTONOMOUS AI SYSTEM - DEMONSTRATION")
    print("=" * 70)

    config = SystemConfig()
    ai_system = AutonomousAISystem(config)

    print("\n1. System Status")
    print("-" * 70)
    print(json.dumps(ai_system.get_system_status(), indent=2))

    print("\n2. Task Execution Examples")
    print("-" * 70)
    tasks = [
        "Create a web scraping project structure",
        "Analyze sales data from csv",
        "Generate a CLI script for report processing",
    ]

    for task in tasks:
        print(f"\nTask: {task}")
        result = ai_system.execute_task(task)
        print(f"Success: {result['success']}")
        print(f"Output: {result['output']}")

    print("\n3. Virtual Embodiment")
    print("-" * 70)
    ai_system.embodiment.move_to(10.0, 20.0, 5.0)
    ai_system.embodiment.add_virtual_object("Workspace", [10.0, 20.0, 0.0])
    print(json.dumps(ai_system.embodiment.sense_virtual_space(), indent=2))

    print("\n4. Self-Awareness")
    print("-" * 70)
    capabilities = ai_system.self_aware.introspect_capabilities()
    print(f"Detected {len(capabilities['classes'])} classes")
    print(f"Detected {len(capabilities['functions'])} top-level functions")

    print("\n" + "=" * 70)
    print("Demonstration complete")
    print("=" * 70)


if __name__ == "__main__":
    demonstrate_system()
    # To enable interactive mode:
    # AutonomousAISystem().interactive_mode()
