"""
Base Agent Class
Provides common functionality for all agents in the CSV Research workflow
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime

from langsmith import traceable

from ..core.state import AgentState

logger = logging.getLogger(__name__)

class BaseAgent(ABC):
    """Abstract base class for all workflow agents"""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize base agent with configuration"""
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.performance_metrics = {}
        
        # Common configuration
        self.debug_mode = config.get("debug_mode", False)
        self.max_retries = config.get("max_retries", 3)
        self.dry_run = config.get("dry_run", False)
        
        self.logger.info(f"Initialized {self.__class__.__name__}")
    
    @abstractmethod
    @traceable
    async def execute(self, state: AgentState) -> AgentState:
        """
        Execute the agent's main logic
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated workflow state
        """
        pass
    
    def log_performance(self, operation: str, duration: float):
        """Log performance metrics for operations"""
        if operation not in self.performance_metrics:
            self.performance_metrics[operation] = []
        
        self.performance_metrics[operation].append(duration)
        
        if self.debug_mode:
            self.logger.debug(f"Operation '{operation}' took {duration:.3f} seconds")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get performance summary for this agent"""
        summary = {}
        
        for operation, durations in self.performance_metrics.items():
            summary[operation] = {
                "count": len(durations),
                "total_time": sum(durations),
                "average_time": sum(durations) / len(durations),
                "min_time": min(durations),
                "max_time": max(durations)
            }
        
        return summary
    
    def validate_state(self, state: AgentState, required_fields: list) -> bool:
        """Validate that required fields are present in state"""
        missing_fields = []
        
        for field in required_fields:
            if field not in state or state.get(field) is None:
                missing_fields.append(field)
        
        if missing_fields:
            self.logger.error(f"Missing required state fields: {missing_fields}")
            return False
        
        return True
    
    def handle_error(self, state: AgentState, error: Exception, operation: str) -> AgentState:
        """Standard error handling for agents"""
        error_msg = f"{self.__class__.__name__} failed during {operation}: {str(error)}"
        self.logger.error(error_msg)
        
        # Update state with error information
        state["error_message"] = error_msg
        state["updated_at"] = datetime.now()
        
        # Add to retry count if applicable
        if "retry_count" in state:
            state["retry_count"] = state.get("retry_count", 0) + 1
        
        return state
    
    async def with_retry(self, operation_func, *args, **kwargs):
        """Execute operation with retry logic"""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                return await operation_func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                self.logger.warning(f"Attempt {attempt + 1} failed: {str(e)}")
                
                if attempt < self.max_retries - 1:
                    # Wait before retry (exponential backoff)
                    import asyncio
                    wait_time = (2 ** attempt) * 0.5
                    await asyncio.sleep(wait_time)
                else:
                    self.logger.error(f"All {self.max_retries} attempts failed")
        
        raise last_exception
    
    def create_checkpoint(self, state: AgentState, checkpoint_name: str) -> AgentState:
        """Create a checkpoint in the workflow state"""
        if "checkpoints" not in state:
            state["checkpoints"] = {}
        
        # Create a lightweight checkpoint (avoid deep copying large objects)
        checkpoint_data = {
            "timestamp": datetime.now().isoformat(),
            "agent": self.__class__.__name__,
            "status": state.get("status"),
            "step_count": len(state.get("execution_results", [])),
            "error_message": state.get("error_message")
        }
        
        state["checkpoints"][checkpoint_name] = checkpoint_data
        self.logger.debug(f"Created checkpoint: {checkpoint_name}")
        
        return state
    
    def get_config_value(self, key: str, default: Any = None) -> Any:
        """Get configuration value with fallback"""
        return self.config.get(key, default)
    
    def is_dry_run(self) -> bool:
        """Check if running in dry-run mode"""
        return self.dry_run
    
    def log_state_transition(self, old_status: str, new_status: str, details: str = ""):
        """Log state transitions for debugging"""
        if self.debug_mode:
            self.logger.debug(f"State transition: {old_status} -> {new_status} | {details}")


class AgentRegistry:
    """Registry for managing agent instances"""
    
    _agents = {}
    
    @classmethod
    def register_agent(cls, name: str, agent_class: type):
        """Register an agent class"""
        cls._agents[name] = agent_class
    
    @classmethod
    def create_agent(cls, name: str, config: Dict[str, Any]) -> BaseAgent:
        """Create an agent instance by name"""
        if name not in cls._agents:
            raise ValueError(f"Unknown agent: {name}")
        
        agent_class = cls._agents[name]
        return agent_class(config)
    
    @classmethod
    def list_agents(cls) -> list:
        """List all registered agents"""
        return list(cls._agents.keys())


# Decorator for agent methods that require state validation
def requires_state_fields(*required_fields):
    """Decorator to validate required state fields"""
    def decorator(func):
        async def wrapper(self, state: AgentState, *args, **kwargs):
            if not self.validate_state(state, required_fields):
                raise ValueError(f"Missing required state fields: {required_fields}")
            return await func(self, state, *args, **kwargs)
        return wrapper
    return decorator


# Decorator for performance tracking
def track_performance(operation_name: str = None):
    """Decorator to track performance of agent operations"""
    def decorator(func):
        async def wrapper(self, *args, **kwargs):
            operation = operation_name or func.__name__
            start_time = datetime.now()
            
            try:
                result = await func(self, *args, **kwargs)
                return result
            finally:
                duration = (datetime.now() - start_time).total_seconds()
                self.log_performance(operation, duration)
        
        return wrapper
    return decorator