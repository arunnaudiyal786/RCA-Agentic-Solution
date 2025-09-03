"""
Logging utilities for CSV Research Agent
Provides structured logging with LangSmith integration
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional
import json

def setup_logging(level: str = "INFO", log_dir: Optional[Path] = None):
    """Setup logging configuration for the application"""
    
    # Create log directory if specified
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Console handler with colored output
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    
    # File handler if log directory provided
    if log_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"csv_research_agent_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)
        
        # Detailed formatter for file
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
    
    # Simple formatter for console
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # Set specific loggers to appropriate levels
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.INFO)
    logging.getLogger("langsmith").setLevel(logging.INFO)
    
    logging.info(f"Logging configured at {level} level")
    if log_dir:
        logging.info(f"Logs will be written to: {log_file}")


class StructuredLogger:
    """Structured logger for workflow events"""
    
    def __init__(self, name: str):
        self.logger = logging.getLogger(name)
        self.workflow_id = None
    
    def set_workflow_id(self, workflow_id: str):
        """Set workflow ID for all subsequent logs"""
        self.workflow_id = workflow_id
    
    def log_workflow_event(self, event_type: str, details: dict, level: str = "INFO"):
        """Log structured workflow event"""
        
        event_data = {
            "event_type": event_type,
            "workflow_id": self.workflow_id,
            "timestamp": datetime.now().isoformat(),
            **details
        }
        
        log_level = getattr(logging, level.upper())
        self.logger.log(log_level, f"{event_type}: {json.dumps(event_data)}")
    
    def log_agent_start(self, agent_name: str, state_summary: dict):
        """Log agent execution start"""
        self.log_workflow_event("AGENT_START", {
            "agent_name": agent_name,
            "state_summary": state_summary
        })
    
    def log_agent_complete(self, agent_name: str, execution_time: float, success: bool):
        """Log agent execution completion"""
        self.log_workflow_event("AGENT_COMPLETE", {
            "agent_name": agent_name,
            "execution_time_seconds": execution_time,
            "success": success
        })
    
    def log_agent_error(self, agent_name: str, error_message: str, error_type: str):
        """Log agent error"""
        self.log_workflow_event("AGENT_ERROR", {
            "agent_name": agent_name,
            "error_message": error_message,
            "error_type": error_type
        }, level="ERROR")
    
    def log_human_interaction(self, interaction_type: str, details: dict):
        """Log human interactions"""
        self.log_workflow_event("HUMAN_INTERACTION", {
            "interaction_type": interaction_type,
            **details
        })
    
    def log_data_operation(self, operation_type: str, table_name: str, records_affected: int):
        """Log data operations on CSV files"""
        self.log_workflow_event("DATA_OPERATION", {
            "operation_type": operation_type,
            "table_name": table_name,
            "records_affected": records_affected
        })
    
    def log_validation_result(self, validation_type: str, is_valid: bool, errors: list, warnings: list):
        """Log validation results"""
        self.log_workflow_event("VALIDATION_RESULT", {
            "validation_type": validation_type,
            "is_valid": is_valid,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "errors": errors[:5],  # Limit to first 5 errors
            "warnings": warnings[:5]  # Limit to first 5 warnings
        })


class WorkflowLogger:
    """High-level workflow logger with context management"""
    
    def __init__(self, workflow_id: str):
        self.workflow_id = workflow_id
        self.logger = StructuredLogger("WorkflowLogger")
        self.logger.set_workflow_id(workflow_id)
        self.start_time = datetime.now()
    
    def log_workflow_start(self, ticket_id: str, operation_type: str):
        """Log workflow start"""
        self.logger.log_workflow_event("WORKFLOW_START", {
            "ticket_id": ticket_id,
            "operation_type": operation_type
        })
    
    def log_workflow_complete(self, status: str, total_records_affected: int):
        """Log workflow completion"""
        duration = (datetime.now() - self.start_time).total_seconds()
        self.logger.log_workflow_event("WORKFLOW_COMPLETE", {
            "status": status,
            "duration_seconds": duration,
            "total_records_affected": total_records_affected
        })
    
    def log_workflow_error(self, error_message: str, error_phase: str):
        """Log workflow error"""
        duration = (datetime.now() - self.start_time).total_seconds()
        self.logger.log_workflow_event("WORKFLOW_ERROR", {
            "error_message": error_message,
            "error_phase": error_phase,
            "duration_seconds": duration
        }, level="ERROR")
    
    def log_plan_generated(self, plan_confidence: float, step_count: int, requires_approval: bool):
        """Log plan generation"""
        self.logger.log_workflow_event("PLAN_GENERATED", {
            "confidence_score": plan_confidence,
            "step_count": step_count,
            "requires_approval": requires_approval
        })
    
    def log_human_approval(self, action: str, approved_by: str, comments: str):
        """Log human approval decision"""
        self.logger.log_human_interaction("APPROVAL_DECISION", {
            "action": action,
            "approved_by": approved_by,
            "comments": comments
        })
    
    def log_execution_step(self, step_id: str, operation_type: str, target_table: str, 
                          records_affected: int, success: bool, execution_time: float):
        """Log execution step"""
        self.logger.log_workflow_event("EXECUTION_STEP", {
            "step_id": step_id,
            "operation_type": operation_type,
            "target_table": target_table,
            "records_affected": records_affected,
            "success": success,
            "execution_time_seconds": execution_time
        })


# Factory function for creating workflow loggers
def create_workflow_logger(workflow_id: str) -> WorkflowLogger:
    """Create a new workflow logger"""
    return WorkflowLogger(workflow_id)


# Context manager for logging agent execution
class AgentExecutionLogger:
    """Context manager for logging agent execution"""
    
    def __init__(self, agent_name: str, workflow_logger: WorkflowLogger):
        self.agent_name = agent_name
        self.workflow_logger = workflow_logger
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.now()
        self.workflow_logger.logger.log_agent_start(self.agent_name, {})
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        execution_time = (datetime.now() - self.start_time).total_seconds()
        success = exc_type is None
        
        if success:
            self.workflow_logger.logger.log_agent_complete(
                self.agent_name, execution_time, success
            )
        else:
            self.workflow_logger.logger.log_agent_error(
                self.agent_name, str(exc_val), exc_type.__name__
            )
        
        return False  # Don't suppress exceptions