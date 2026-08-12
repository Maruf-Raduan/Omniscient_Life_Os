"""
Omniscient Agent - Function Calling (The Hands)
Tool implementations for Gemini Live API.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from typing import Any

from memory import save_memory as _save_memory, search_memory as _search_memory


# Allowed base commands for safe terminal execution
ALLOWED_COMMANDS = {"cd", "python", "python3", "g++", "./a.out"}


def execute_terminal(command: str) -> dict[str, Any]:
    """
    Safely run terminal commands. Allowed: cd, python/python3 scripts,
    g++ compilation, ./a.out execution.
    Returns dict with stdout, stderr, returncode.
    """
    try:
        args = shlex.split(command)
    except ValueError as e:
        return {
            "stdout": "",
            "stderr": f"Error parsing command: {e}",
            "returncode": -1,
        }

    if not args:
        return {
            "stdout": "",
            "stderr": "Empty command provided.",
            "returncode": -1,
        }

    base_cmd = args[0]
    if base_cmd not in ALLOWED_COMMANDS:
        return {
            "stdout": "",
            "stderr": "Command not allowed. Only cd, python scripts, g++, and ./a.out are permitted.",
            "returncode": -1,
        }

    if base_cmd in {"python", "python3"}:
        # Require a script path; disallow `-c` / `-m` (arbitrary code/module execution)
        script_pos = None
        i = 1
        while i < len(args):
            tok = args[i]
            if tok in {"-c", "-m"}:
                script_pos = -1
                break
            if tok == "--":
                script_pos = i + 1 if i + 1 < len(args) else None
                break
            if not tok.startswith("-"):
                script_pos = i
                break
            i += 1
        if script_pos in {None, -1}:
            return {
                "stdout": "",
                "stderr": "Only executing Python scripts by filename is permitted (no -c/-m).",
                "returncode": -1,
            }

    if base_cmd == "cd":
        if len(args) < 2:
            path = os.path.expanduser("~")
        else:
            path = args[1]
        try:
            os.chdir(path)
            return {
                "stdout": f"Changed directory to {os.getcwd()}",
                "stderr": "",
                "returncode": 0,
            }
        except Exception as e:
            return {
                "stdout": "",
                "stderr": str(e),
                "returncode": -1,
            }

    try:
        result = subprocess.run(
            args,
            shell=False,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=None,  # Uses current working directory
        )
        return {
            "stdout": result.stdout or "",
            "stderr": result.stderr or "",
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "stdout": "",
            "stderr": "Command timed out after 60 seconds.",
            "returncode": -1,
        }
    except Exception as e:
        return {
            "stdout": "",
            "stderr": str(e),
            "returncode": -1,
        }


def save_memory(fact: str, collection=None) -> str:
    """Save a fact to ChromaDB. Returns document ID."""
    return _save_memory(fact, collection)


def search_memory(query: str, n_results: int = 5, collection=None) -> list[dict]:
    """Search ChromaDB for relevant past context."""
    return _search_memory(query, n_results, collection)


# Build Gemini Live API tools (types.Tool with FunctionDeclarations)
def get_gemini_tools():
    """Return types.Tool list for LiveConnectConfig."""
    from google.genai import types

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="execute_terminal",
                    description="Run a terminal command. Allowed: cd (directory navigation), python/python3 (run Python scripts), g++ (compile C++), ./a.out (run compiled binary). Returns stdout and stderr.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "The shell command to execute (e.g., 'cd /tmp', 'python plot.py', 'g++ main.cpp -o a.out', './a.out')",
                            },
                        },
                        "required": ["command"],
                    },
                ),
                types.FunctionDeclaration(
                    name="save_memory",
                    description="Save a fact or piece of information to long-term memory. Use for: meals eaten, research notes, habits, sleep schedule, diet goals, project context, etc.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {
                            "fact": {
                                "type": "string",
                                "description": "The fact or information to store (e.g., 'User ate biryani for lunch', 'User is modeling short-range artillery trajectories')",
                            },
                        },
                        "required": ["fact"],
                    },
                ),
                types.FunctionDeclaration(
                    name="search_memory",
                    description="Search long-term memory for past context. Use to answer questions about habits, past meals, research notes, sleep schedule, diet goals, etc.",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query (e.g., 'diet goals', 'past meals', 'sleep schedule')",
                            },
                            "n_results": {
                                "type": "integer",
                                "description": "Number of results to return (default 5)",
                            },
                        },
                        "required": ["query"],
                    },
                ),
            ]
        )
    ]
