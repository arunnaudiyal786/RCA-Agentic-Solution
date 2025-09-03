# src/utils/langsmith_integration.py
"""
Complete LangSmith integration for CSV Research Agent
Provides tracing, monitoring, evaluation, and feedback collection
"""

import os
import asyncio
from typing import Dict, Any, List, Optional, Callable
from datetime import datetime
import json
import functools

from langsmith import Client, traceable
from langsmith.run_helpers import tracing_context
from langsmith.wrappers import wrap_openai
from langchain.callbacks import LangChainTracer
from langchain.callbacks.manager import CallbackManager

class LangSmithIntegration:
    """Comprehensive LangSmith integration for the CSV Research Agent"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.client = None
        self.project_name = config.get("langchain_project", "csv-research-agent")
        self.setup_langsmith()
    
    def setup_langsmith(self):
        """Initialize LangSmith client and configuration"""
        
        # Set environment variables
        os.environ["LANGCHAIN_TRACING_V2"] = str(self.config.get("langchain_tracing_v2", True))
        os.environ["LANGCHAIN_PROJECT"] = self.project_name
        
        if self.config.get("langchain_api_key"):
            os.environ["LANGCHAIN_API_KEY"] = self.config["langchain_api_key"]
        
        if self.config.get("langchain_endpoint"):
            os.environ["LANGCHAIN_ENDPOINT"] = self.config["langchain_endpoint"]
        
        try:
            self.client = Client()
            print(f"✅ LangSmith initialized for project: {self.project_name}")
        except Exception as e:
            print(f"⚠️ LangSmith initialization failed: {str(e)}")
            self.client = None
    
    def get_callback_manager(self) -> CallbackManager:
        """Get callback manager with LangSmith tracer"""
        tracer = LangChainTracer(project_name=self.project_name)
        return CallbackManager([tracer])