#!/usr/bin/env python3
"""
LangGraph Application Entry Point
Exports the graph for use with langgraph dev server
"""

import sys
from pathlib import Path
from typing import Dict, Any

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from config import settings
from src.core.workflow import create_workflow

# Configuration for the development server
config = {
    "debug_mode": True,
    "dry_run": False,
    "require_human_approval": True,
    "approval_timeout_minutes": 30,
    "max_retries": 3,
    "csv_files_dir": str(settings.csv_files_dir),
    "metadata_dir": str(settings.metadata_dir),
    "chroma_persist_directory": str(settings.chroma_persist_directory),
    "chroma_collection_name": settings.chroma_collection_name
}

# Create the workflow instance
workflow_instance = create_workflow(config)

# Export the compiled graph for LangGraph dev server
graph = workflow_instance.workflow.compile()