"""
Action Plan Parser.

Parses structured text output from the decoder into executable ActionPlan objects.
Includes fallback rule-based parsing for malformed neural outputs.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ActionStep:
    """A single executable step in an action plan."""
    action_type: str  # create_file, write_code, execute, create_dir, install, etc.
    parameters: Dict[str, str] = field(default_factory=dict)
    code_content: Optional[str] = None
    description: str = ""


@dataclass
class ActionPlan:
    """A complete action plan parsed from decoder output."""
    intent: str = "unknown"
    language: Optional[str] = None
    steps: List[ActionStep] = field(default_factory=list)
    raw_text: str = ""
    confidence: float = 0.0
    parse_method: str = "neural"  # 'neural' or 'fallback'


def parse_action_plan(decoded_text: str) -> ActionPlan:
    """
    Parse structured decoder output into an ActionPlan.

    Expected format:
    [PLAN] [INTENT] <intent> [/INTENT] [LANG] <lang> [/LANG]
    [STEPS]
        [STEP] <action_type> <params> [/STEP]
        [STEP] write_code target="file.py" | <code> [/STEP]
    [/STEPS] [/PLAN]

    Falls back to rule-based parsing if structure is malformed.
    """
    plan = ActionPlan(raw_text=decoded_text)

    try:
        # Try structured parsing first
        parsed = _parse_structured(decoded_text)
        if parsed and parsed.steps:
            parsed.parse_method = "neural"
            return parsed
    except Exception as e:
        logger.debug(f"Structured parsing failed: {e}")

    # Fallback: rule-based parsing
    try:
        fallback = _parse_fallback(decoded_text)
        if fallback and fallback.steps:
            fallback.parse_method = "fallback"
            return fallback
    except Exception as e:
        logger.debug(f"Fallback parsing failed: {e}")

    # Last resort: single-step plan from raw text
    plan.steps = [
        ActionStep(
            action_type="raw_execute",
            description=decoded_text[:500],
        )
    ]
    plan.parse_method = "fallback"
    return plan


def _parse_structured(text: str) -> Optional[ActionPlan]:
    """Parse well-formed structured output."""
    plan = ActionPlan(raw_text=text)

    # Extract intent
    intent_match = re.search(
        r"\[INTENT\]\s*(.*?)\s*\[/INTENT\]", text, re.DOTALL
    )
    if intent_match:
        plan.intent = intent_match.group(1).strip()

    # Extract language
    lang_match = re.search(
        r"\[LANG\]\s*(.*?)\s*\[/LANG\]", text, re.DOTALL
    )
    if lang_match:
        plan.language = lang_match.group(1).strip()

    # Extract steps
    steps_match = re.search(
        r"\[STEPS\](.*?)\[/STEPS\]", text, re.DOTALL
    )
    if steps_match:
        steps_text = steps_match.group(1)
        step_pattern = re.compile(
            r"\[STEP\](.*?)\[/STEP\]", re.DOTALL
        )

        for step_match in step_pattern.finditer(steps_text):
            step_content = step_match.group(1).strip()
            step = _parse_single_step(step_content)
            if step:
                plan.steps.append(step)

    if plan.intent != "unknown" or plan.steps:
        plan.confidence = 0.8
        return plan

    return None


def _parse_single_step(content: str) -> Optional[ActionStep]:
    """Parse a single step's content."""
    # Check for code content (delimited by |)
    code_content = None
    if "|" in content:
        parts = content.split("|", 1)
        header = parts[0].strip()
        code_content = parts[1].strip()
    else:
        header = content.strip()

    if not header:
        return None

    # Extract action type (first word)
    words = header.split()
    action_type = words[0] if words else "unknown"

    # Extract parameters (key="value" or key=value patterns)
    params = {}
    param_pattern = re.compile(r'(\w+)=(?:"([^"]*?)"|(\S+))')
    for match in param_pattern.finditer(header):
        key = match.group(1)
        value = match.group(2) if match.group(2) is not None else match.group(3)
        params[key] = value

    # Rest of header as description
    desc_start = len(action_type)
    for m in param_pattern.finditer(header):
        desc_start = max(desc_start, m.end())
    description = header[len(action_type):].strip()
    # Remove param matches from description
    for key in params:
        description = re.sub(
            rf'{key}=(?:"[^"]*?"|\S+)', "", description
        ).strip()

    return ActionStep(
        action_type=action_type,
        parameters=params,
        code_content=code_content,
        description=description,
    )


def _parse_fallback(text: str) -> Optional[ActionPlan]:
    """
    Rule-based fallback parser for when neural output is malformed.
    Attempts to extract intent and steps from free-form text.
    """
    plan = ActionPlan(raw_text=text)
    text_lower = text.lower()

    # Detect intent from keywords
    intent_keywords = {
        "create_project": ["create project", "set up project", "scaffold", "new project"],
        "create_file": ["create file", "make file", "write file", "generate file"],
        "create_directory": ["create folder", "create directory", "make dir", "mkdir"],
        "run_command": ["run", "execute", "start", "launch"],
        "install_package": ["install", "pip install", "add package", "add dependency"],
        "analyze_data": ["analyze", "analysis", "statistics", "visualize"],
        "scrape_web": ["scrape", "crawl", "fetch page", "download page"],
        "search_files": ["search", "find file", "locate", "look for"],
        "organize_files": ["organize", "sort", "arrange", "clean up"],
        "system_info": ["system info", "disk usage", "memory", "cpu", "processes"],
        "modify_code": ["modify", "edit code", "add function", "fix bug", "refactor"],
        "self_inspect": ["capabilities", "what can you", "introspect", "self-aware"],
        "self_modify": ["improve yourself", "self-modify", "upgrade", "evolve"],
        "record_audio": ["record", "listen", "microphone", "audio"],
        "capture_image": ["capture", "photo", "camera", "screenshot"],
    }

    for intent, keywords in intent_keywords.items():
        if any(kw in text_lower for kw in keywords):
            plan.intent = intent
            break

    # Detect language
    lang_keywords = {
        "python": ["python", "py", "flask", "django", "fastapi", "pandas"],
        "javascript": ["javascript", "js", "node", "react", "express", "npm"],
        "typescript": ["typescript", "ts"],
        "bash": ["bash", "shell", "sh"],
        "rust": ["rust", "cargo"],
        "go": ["golang", "go "],
        "java": ["java", "spring", "maven"],
    }
    for lang, keywords in lang_keywords.items():
        if any(kw in text_lower for kw in keywords):
            plan.language = lang
            break

    # Generate steps based on intent
    steps = _generate_fallback_steps(plan.intent, text)
    plan.steps = steps
    plan.confidence = 0.5

    return plan if plan.steps else None


def _generate_fallback_steps(intent: str, text: str) -> List[ActionStep]:
    """Generate reasonable steps for a given intent."""
    steps = []

    if intent == "create_project":
        steps = [
            ActionStep(
                action_type="create_dir",
                description="Create project directory structure",
            ),
            ActionStep(
                action_type="create_file",
                description="Generate main application file",
                parameters={"template": "auto"},
            ),
            ActionStep(
                action_type="create_file",
                description="Generate requirements.txt",
                parameters={"filename": "requirements.txt"},
            ),
            ActionStep(
                action_type="create_file",
                description="Generate README.md",
                parameters={"filename": "README.md"},
            ),
        ]
    elif intent == "create_file":
        steps = [
            ActionStep(
                action_type="create_file",
                description=text,
                parameters={"template": "auto"},
            ),
        ]
    elif intent == "run_command":
        steps = [
            ActionStep(
                action_type="execute",
                description=text,
            ),
        ]
    elif intent == "install_package":
        # Extract package name
        pkg_match = re.search(
            r"install\s+([\w\-]+)", text, re.IGNORECASE
        )
        pkg = pkg_match.group(1) if pkg_match else "unknown"
        steps = [
            ActionStep(
                action_type="install",
                parameters={"package": pkg},
                description=f"Install {pkg}",
            ),
        ]
    elif intent == "analyze_data":
        steps = [
            ActionStep(
                action_type="create_file",
                description="Generate analysis script",
                parameters={"template": "data_analysis"},
            ),
            ActionStep(
                action_type="execute",
                description="Run analysis script",
            ),
        ]
    elif intent == "scrape_web":
        steps = [
            ActionStep(
                action_type="install",
                parameters={"package": "beautifulsoup4"},
                description="Install scraping dependencies",
            ),
            ActionStep(
                action_type="create_file",
                description="Generate scraper script",
                parameters={"template": "web_scraper"},
            ),
        ]
    elif intent == "system_info":
        steps = [
            ActionStep(
                action_type="execute",
                description="Get system information",
                parameters={"category": "system_info"},
            ),
        ]
    elif intent in ("self_inspect", "self_modify"):
        steps = [
            ActionStep(
                action_type=intent,
                description=text,
            ),
        ]
    else:
        # Generic: try to execute as a single task
        steps = [
            ActionStep(
                action_type="auto",
                description=text[:500],
            ),
        ]

    return steps


def action_plan_to_text(plan: ActionPlan) -> str:
    """Serialize an ActionPlan back to structured text format."""
    parts = ["[PLAN]"]

    if plan.intent:
        parts.append(f"[INTENT] {plan.intent} [/INTENT]")
    if plan.language:
        parts.append(f"[LANG] {plan.language} [/LANG]")

    if plan.steps:
        parts.append("[STEPS]")
        for step in plan.steps:
            step_text = step.action_type
            for k, v in step.parameters.items():
                step_text += f' {k}="{v}"'
            if step.description:
                step_text += f" {step.description}"
            if step.code_content:
                step_text += f" | {step.code_content}"
            parts.append(f"[STEP] {step_text} [/STEP]")
        parts.append("[/STEPS]")

    parts.append("[/PLAN]")
    return " ".join(parts)
