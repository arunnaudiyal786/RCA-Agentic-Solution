"""
State management for CSV Research Agent workflow
Defines the shared state structure used across all agents
"""

from typing import Dict, List, Optional, Any, Union, Callable
from typing_extensions import TypedDict
from datetime import datetime
from enum import Enum
import uuid

class WorkflowStatus(Enum):
    """Workflow execution status"""
    INITIALIZED = "initialized"
    PLANNING = "planning"
    AWAITING_APPROVAL = "awaiting_approval"
    EXECUTING = "executing"
    VALIDATING = "validating"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class OperationType(Enum):
    """Types of operations that can be performed"""
    INSERT = "insert"
    UPDATE = "update"
    DELETE = "delete"
    BULK_UPDATE = "bulk_update"
    BULK_INSERT = "bulk_insert"

class ValidationResult(TypedDict):
    """Structure for validation results"""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    details: Dict[str, Any]

class CSVInspectionResult(TypedDict):
    """Structure for CSV inspection results"""
    file_name: str
    exists: bool
    record_count: int
    schema_valid: bool
    missing_columns: List[str]
    data_quality_issues: List[str]
    business_rule_violations: List[str]
    sample_data: Dict[str, Any]
    relevant_records: List[Dict[str, Any]]

class ResolutionStep(TypedDict):
    """Individual step in the resolution plan"""
    step_id: str
    description: str
    operation_type: OperationType
    target_table: str
    conditions: Dict[str, Any]
    data_changes: Dict[str, Any]
    validation_rules: List[str]
    risk_level: str  # low, medium, high
    estimated_records_affected: int

class ResolutionPlan(TypedDict):
    """Complete resolution plan structure"""
    plan_id: str
    summary: str
    confidence_score: float  # 0.0 to 1.0
    historical_matches: List[Dict[str, Any]]
    steps: List[ResolutionStep]
    risks: List[str]
    rollback_strategy: str
    estimated_duration: int  # in minutes
    requires_approval: bool

class HumanFeedback(TypedDict):
    """Structure for human feedback on plans"""
    feedback_id: str
    timestamp: datetime
    action: str  # approve, reject, modify
    comments: str
    modifications: Dict[str, Any]
    approved_by: str

class ExecutionResult(TypedDict):
    """Results from executing a resolution step"""
    step_id: str
    success: bool
    records_affected: int
    execution_time: float  # in seconds
    backup_path: Optional[str]
    error_message: Optional[str]
    changes_summary: Dict[str, Any]

class AgentState(TypedDict):
    """Main state structure shared across all agents in the workflow"""
    
    # Workflow Management (mostly optional for UI)
    workflow_id: Optional[str]
    status: Optional[WorkflowStatus]
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
    error_message: Optional[str]
    
    # Input Data (all optional for LangGraph Studio compatibility)
    jira_ticket: Optional[Dict[str, Any]]
    csv_metadata: Optional[Dict[str, Dict[str, Any]]]  # Schema definitions for each CSV
    business_rules: Optional[Dict[str, Any]]  # Business rules and validations
    
    # Historical Context (all optional)
    historical_tickets: Optional[List[Dict[str, Any]]]  # Retrieved similar tickets
    historical_embeddings: Optional[List[float]]  # Vector representations
    similarity_scores: Optional[List[float]]  # Similarity to current ticket
    
    # CSV Inspection Results (all optional)
    csv_inspection_results: Optional[Dict[str, CSVInspectionResult]]  # Per CSV file
    data_quality_assessment: Optional[Dict[str, Any]]
    cross_table_analysis: Optional[Dict[str, Any]]
    
    # Planning Phase (all optional)
    resolution_plan: Optional[ResolutionPlan]
    alternative_plans: Optional[List[ResolutionPlan]]  # Alternative approaches
    planning_confidence: Optional[float]
    planning_reasoning: Optional[str]
    
    # Human Approval (all optional)
    human_feedback: Optional[HumanFeedback]
    approval_required: Optional[bool]
    approval_timeout: Optional[datetime]
    
    # Execution Phase (all optional)
    execution_status: Optional[Dict[str, str]]  # Per step status
    execution_results: Optional[List[ExecutionResult]]
    backup_locations: Optional[Dict[str, str]]  # File backups before changes
    transaction_log: Optional[List[Dict[str, Any]]]  # Detailed change log
    
    # Validation Phase (all optional)
    pre_execution_snapshots: Optional[Dict[str, Any]]  # Data before changes
    post_execution_validation: Optional[Dict[str, ValidationResult]]
    final_verification: Optional[ValidationResult]
    
    # Metrics and Monitoring (all optional)
    agent_performance: Optional[Dict[str, float]]  # Timing for each agent
    token_usage: Optional[Dict[str, int]]  # LLM token consumption
    cost_tracking: Optional[Dict[str, float]]  # Estimated costs
    
    # Configuration (all optional)
    max_retries: Optional[int]
    retry_count: Optional[int]
    debug_mode: Optional[bool]
    dry_run: Optional[bool]  # Execute without making actual changes

class StateManager:
    """Utility class for managing workflow state"""
    
    @staticmethod
    def create_initial_state(jira_ticket: Dict[str, Any], 
                           csv_metadata: Dict[str, Dict[str, Any]],
                           business_rules: Dict[str, Any]) -> AgentState:
        """Create initial state for a new workflow"""
        workflow_id = str(uuid.uuid4())
        timestamp = datetime.now()
        
        return AgentState(
            # Workflow Management
            workflow_id=workflow_id,
            status=WorkflowStatus.INITIALIZED,
            created_at=timestamp,
            updated_at=timestamp,
            error_message=None,
            
            # Input Data
            jira_ticket=jira_ticket,
            csv_metadata=csv_metadata,
            business_rules=business_rules,
            
            # Historical Context
            historical_tickets=[],
            historical_embeddings=None,
            similarity_scores=[],
            
            # CSV Inspection Results
            csv_inspection_results={},
            data_quality_assessment={},
            cross_table_analysis={},
            
            # Planning Phase
            resolution_plan=None,
            alternative_plans=[],
            planning_confidence=0.0,
            planning_reasoning="",
            
            # Human Approval
            human_feedback=None,
            approval_required=True,
            approval_timeout=None,
            
            # Execution Phase
            execution_status={},
            execution_results=[],
            backup_locations={},
            transaction_log=[],
            
            # Validation Phase
            pre_execution_snapshots={},
            post_execution_validation={},
            final_verification=None,
            
            # Metrics and Monitoring
            agent_performance={},
            token_usage={},
            cost_tracking={},
            
            # Configuration
            max_retries=3,
            retry_count=0,
            debug_mode=False,
            dry_run=False
        )
    
    @staticmethod
    def update_status(state: AgentState, new_status: WorkflowStatus, 
                     error_message: Optional[str] = None) -> AgentState:
        """Update workflow status and timestamp"""
        state["status"] = new_status
        state["updated_at"] = datetime.now()
        if error_message:
            state["error_message"] = error_message
        return state
    
    @staticmethod
    def add_execution_result(state: AgentState, result: ExecutionResult) -> AgentState:
        """Add execution result to state"""
        state["execution_results"].append(result)
        state["execution_status"][result["step_id"]] = "completed" if result["success"] else "failed"
        state["updated_at"] = datetime.now()
        return state
    
    @staticmethod
    def track_agent_performance(state: AgentState, agent_name: str, 
                              execution_time: float) -> AgentState:
        """Track performance metrics for an agent"""
        state["agent_performance"][agent_name] = execution_time
        return state
    
    @staticmethod
    def is_workflow_complete(state: AgentState) -> bool:
        """Check if workflow has completed successfully"""
        return state["status"] in [WorkflowStatus.COMPLETED, WorkflowStatus.FAILED, WorkflowStatus.CANCELLED]
    
    @staticmethod
    def can_proceed_to_execution(state: AgentState) -> bool:
        """Check if workflow can proceed to execution phase"""
        return (state["resolution_plan"] is not None and 
                (not state["approval_required"] or 
                 (state["human_feedback"] is not None and 
                  state["human_feedback"]["action"] == "approve")))
    
    @staticmethod
    def get_workflow_summary(state: AgentState) -> Dict[str, Any]:
        """Generate a summary of the current workflow state"""
        return {
            "workflow_id": state["workflow_id"],
            "status": state["status"].value,
            "ticket_id": state["jira_ticket"].get("ticket_id", "unknown"),
            "created_at": state["created_at"].isoformat(),
            "updated_at": state["updated_at"].isoformat(),
            "has_plan": state["resolution_plan"] is not None,
            "plan_confidence": state["planning_confidence"],
            "approval_status": (
                "approved" if (state.get("human_feedback") or {}).get("action") == "approve" 
                else "pending" if state.get("approval_required", False)
                else "not_required"
            ),
            "execution_progress": {
                "total_steps": len(state.get("resolution_plan", {}).get("steps", [])),
                "completed_steps": len([r for r in (state.get("execution_results") or []) if r.get("success", False)]),
                "failed_steps": len([r for r in (state.get("execution_results") or []) if not r.get("success", False)])
            },
            "validation_status": "completed" if state.get("final_verification") else "pending",
            "total_records_affected": sum(r.get("records_affected", 0) for r in (state.get("execution_results") or [])),
            "error_message": state.get("error_message")
        }

# Type hints for commonly used state operations
StateUpdate = Dict[str, Any]
StateValidator = Callable[[AgentState], bool]
StateTransformer = Callable[[AgentState], AgentState]