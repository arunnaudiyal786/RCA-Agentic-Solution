"""
LangSmith-enhanced workflow orchestration
"""

import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langsmith import traceable, Client
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example

from .state import AgentState, StateManager, WorkflowStatus
from ..agents.planning_agent import PlanningAgent
from ..agents.csv_inspector_agent import CSVInspectorAgent
from ..agents.execution_agent import ExecutionAgent
from ..agents.validation_agent import ValidationAgent
from ..utils.langsmith_integration import LangSmithIntegration

logger = logging.getLogger(__name__)

class LangSmithEnhancedWorkflow:
    """Workflow with comprehensive LangSmith integration"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Initialize LangSmith integration
        self.langsmith = LangSmithIntegration(config)
        self.client = self.langsmith.client
        
        # Initialize agents with LangSmith callbacks
        callback_manager = self.langsmith.get_callback_manager()
        
        agent_config = {**config, "callback_manager": callback_manager}
        self.planning_agent = PlanningAgent(agent_config)
        self.csv_inspector = CSVInspectorAgent(agent_config)
        self.execution_agent = ExecutionAgent(agent_config)
        self.validation_agent = ValidationAgent(agent_config)
        
        # Setup workflow
        self.workflow = self._build_workflow()
        self.memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=self.memory)
    
    def _build_workflow(self) -> StateGraph:
        """Build LangGraph workflow with enhanced tracing"""
        
        workflow = StateGraph(AgentState)
        
        # Add nodes with tracing
        workflow.add_node("planning", self._traced_planning_node)
        workflow.add_node("csv_inspection", self._traced_csv_inspection_node)
        workflow.add_node("human_approval", self._traced_human_approval_node)
        workflow.add_node("execution", self._traced_execution_node)
        workflow.add_node("validation", self._traced_validation_node)
        workflow.add_node("completion", self._traced_completion_node)
        workflow.add_node("error_handler", self._traced_error_handler_node)
        
        # Set up edges (same as original workflow)
        workflow.set_entry_point("planning")
        workflow.add_edge("planning", "csv_inspection")
        
        workflow.add_conditional_edges(
            "csv_inspection",
            self._should_proceed_to_approval,
            {"approve": "human_approval", "error": "error_handler"}
        )
        
        workflow.add_conditional_edges(
            "human_approval",
            self._process_human_decision,
            {"execute": "execution", "revise": "planning", "reject": "completion"}
        )
        
        workflow.add_conditional_edges(
            "execution",
            self._should_proceed_to_validation,
            {"validate": "validation", "error": "error_handler"}
        )
        
        workflow.add_conditional_edges(
            "validation",
            self._should_complete_workflow,
            {"complete": "completion", "retry": "execution", "error": "error_handler"}
        )
        
        workflow.add_edge("completion", END)
        workflow.add_edge("error_handler", END)
        
        return workflow
    
    @traceable(
        name="planning_agent_execution",
        metadata={"agent_type": "planning", "step": 1}
    )
    async def _traced_planning_node(self, state: AgentState) -> AgentState:
        """Planning node with comprehensive tracing"""
        
        # Log input state
        if self.client:
            self.client.create_run(
                name="planning_input",
                run_type="llm",
                inputs={
                    "ticket_id": state["jira_ticket"].get("ticket_id"),
                    "ticket_summary": state["jira_ticket"].get("summary"),
                    "operation_type": state["jira_ticket"].get("operation_type")
                }
            )
        
        try:
            # Execute planning with timing
            start_time = datetime.now()
            updated_state = await self.planning_agent.execute(state)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Log outputs and metrics
            if self.client:
                plan = updated_state.get("resolution_plan", {})
                self.client.create_run(
                    name="planning_output",
                    run_type="llm",
                    outputs={
                        "plan_confidence": updated_state.get("planning_confidence", 0),
                        "steps_count": len(plan.get("steps", [])),
                        "requires_approval": plan.get("requires_approval", True),
                        "execution_time": execution_time
                    }
                )
            
            return updated_state
            
        except Exception as e:
            # Log error
            if self.client:
                self.client.create_run(
                    name="planning_error",
                    run_type="llm",
                    error=str(e)
                )
            raise
    
    @traceable(
        name="csv_inspection_execution", 
        metadata={"agent_type": "csv_inspector", "step": 2}
    )
    async def _traced_csv_inspection_node(self, state: AgentState) -> AgentState:
        """CSV inspection with detailed tracing"""
        
        try:
            start_time = datetime.now()
            updated_state = await self.csv_inspector.execute(state)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Log inspection results
            if self.client:
                inspection_results = updated_state.get("csv_inspection_results", {})
                quality_assessment = updated_state.get("data_quality_assessment", {})
                
                self.client.create_run(
                    name="csv_inspection_output",
                    run_type="tool",
                    outputs={
                        "files_inspected": len(inspection_results),
                        "quality_score": quality_assessment.get("overall_score", 0),
                        "critical_issues": len(quality_assessment.get("critical_issues", [])),
                        "execution_time": execution_time
                    }
                )
            
            return updated_state
            
        except Exception as e:
            if self.client:
                self.client.create_run(name="csv_inspection_error", run_type="tool", error=str(e))
            raise
    
    @traceable(name="human_approval_process", metadata={"step": 3})
    async def _traced_human_approval_node(self, state: AgentState) -> AgentState:
        """Human approval with interaction tracking"""
        
        state = StateManager.update_status(state, WorkflowStatus.AWAITING_APPROVAL)
        
        # Log approval request
        if self.client:
            plan = state.get("resolution_plan", {})
            self.client.create_run(
                name="approval_request",
                run_type="retriever",
                inputs={
                    "plan_summary": plan.get("summary", ""),
                    "steps_count": len(plan.get("steps", [])),
                    "confidence": state.get("planning_confidence", 0),
                    "requires_approval": plan.get("requires_approval", True)
                }
            )
        
        # Simulate or wait for human input
        await self._request_human_approval(state)
        
        # Log approval decision
        if self.client and state.get("human_feedback"):
            feedback = state["human_feedback"]
            self.client.create_run(
                name="approval_decision",
                run_type="retriever",
                outputs={
                    "action": feedback.get("action", "unknown"),
                    "approved_by": feedback.get("approved_by", "unknown"),
                    "comments": feedback.get("comments", "")
                }
            )
        
        return state
    
    @traceable(name="execution_agent_run", metadata={"agent_type": "execution", "step": 4})
    async def _traced_execution_node(self, state: AgentState) -> AgentState:
        """Execution with detailed change tracking"""
        
        try:
            start_time = datetime.now()
            updated_state = await self.execution_agent.execute(state)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Log execution results
            if self.client:
                execution_results = updated_state.get("execution_results", [])
                total_records = sum(r.get("records_affected", 0) for r in execution_results)
                successful_steps = sum(1 for r in execution_results if r["success"])
                
                self.client.create_run(
                    name="execution_output",
                    run_type="tool",
                    outputs={
                        "total_steps": len(execution_results),
                        "successful_steps": successful_steps,
                        "total_records_affected": total_records,
                        "execution_time": execution_time,
                        "dry_run": self.config.get("dry_run", False)
                    }
                )
            
            return updated_state
            
        except Exception as e:
            if self.client:
                self.client.create_run(name="execution_error", run_type="tool", error=str(e))
            raise
    
    @traceable(name="validation_agent_run", metadata={"agent_type": "validation", "step": 5})
    async def _traced_validation_node(self, state: AgentState) -> AgentState:
        """Validation with comprehensive result tracking"""
        
        try:
            start_time = datetime.now()
            updated_state = await self.validation_agent.execute(state)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            # Log validation results
            if self.client:
                validation = updated_state.get("final_verification", {})
                self.client.create_run(
                    name="validation_output",
                    run_type="tool",
                    outputs={
                        "is_valid": validation.get("is_valid", False),
                        "error_count": len(validation.get("errors", [])),
                        "warning_count": len(validation.get("warnings", [])),
                        "validation_time": execution_time
                    }
                )
            
            return updated_state
            
        except Exception as e:
            if self.client:
                self.client.create_run(name="validation_error", run_type="tool", error=str(e))
            raise
    
    @traceable(name="workflow_completion", metadata={"step": 6})
    async def _traced_completion_node(self, state: AgentState) -> AgentState:
        """Completion with final metrics"""
        
        state = StateManager.update_status(state, WorkflowStatus.COMPLETED)
        
        # Log final workflow metrics
        if self.client:
            summary = StateManager.get_workflow_summary(state)
            self.client.create_run(
                name="workflow_completion",
                run_type="chain",
                outputs={
                    "workflow_status": summary["status"],
                    "total_duration": summary.get("duration", 0),
                    "plan_confidence": summary.get("plan_confidence", 0),
                    "records_affected": summary.get("total_records_affected", 0),
                    "validation_passed": summary.get("validation_status") == "completed"
                }
            )
        
        return state
    
    @traceable(name="error_handling", metadata={"step": "error"})
    async def _traced_error_handler_node(self, state: AgentState) -> AgentState:
        """Error handling with detailed error tracking"""
        
        error_message = state.get("error_message", "Unknown error")
        
        # Log error details
        if self.client:
            self.client.create_run(
                name="workflow_error",
                run_type="chain",
                error=error_message,
                inputs={
                    "workflow_id": state["workflow_id"],
                    "status": state["status"].value,
                    "error_phase": self._determine_error_phase(state)
                }
            )
        
        return StateManager.update_status(state, WorkflowStatus.FAILED)
    
    # Decision functions (same as original)
    def _should_proceed_to_approval(self, state: AgentState) -> str:
        return "error" if state["status"] == WorkflowStatus.FAILED else "approve"
    
    def _process_human_decision(self, state: AgentState) -> str:
        if not state.get("human_feedback"):
            return "execute"
        action = state["human_feedback"]["action"]
        return {"approve": "execute", "reject": "reject", "modify": "revise"}.get(action, "execute")
    
    def _should_proceed_to_validation(self, state: AgentState) -> str:
        return "error" if state["status"] == WorkflowStatus.FAILED else "validate"
    
    def _should_complete_workflow(self, state: AgentState) -> str:
        if state["status"] == WorkflowStatus.FAILED:
            return "error"
        validation = state.get("final_verification", {})
        if validation and not validation["is_valid"] and state["retry_count"] < state["max_retries"]:
            state["retry_count"] += 1
            return "retry"
        return "complete"
    
    def _determine_error_phase(self, state: AgentState) -> str:
        """Determine which phase the error occurred in"""
        status = state.get("status", WorkflowStatus.FAILED)
        if status == WorkflowStatus.PLANNING:
            return "planning"
        elif status == WorkflowStatus.EXECUTING:
            return "execution"
        elif status == WorkflowStatus.VALIDATING:
            return "validation"
        else:
            return "unknown"
    
    async def _request_human_approval(self, state: AgentState):
        """Handle human approval (same as original)"""
        if not self.config.get("require_human_approval", True):
            await asyncio.sleep(1)
            from ..core.state import HumanFeedback
            state["human_feedback"] = HumanFeedback(
                feedback_id=str(datetime.now().timestamp()),
                timestamp=datetime.now(),
                action="approve",
                comments="Auto-approved for demo",
                modifications={},
                approved_by="system"
            )
    
    @traceable(name="full_workflow_execution", metadata={"workflow_type": "csv_research_agent"})
    async def execute_workflow(self, 
                             jira_ticket: Dict[str, Any],
                             csv_metadata: Dict[str, Dict[str, Any]],
                             business_rules: Dict[str, Any],
                             config_override: Optional[Dict[str, Any]] = None) -> AgentState:
        """Execute workflow with comprehensive tracing"""
        
        # Apply config overrides
        if config_override:
            self.config.update(config_override)
        
        # Create initial state
        initial_state = StateManager.create_initial_state(
            jira_ticket=jira_ticket,
            csv_metadata=csv_metadata,
            business_rules=business_rules
        )
        
        # Apply configuration
        initial_state["debug_mode"] = self.config.get("debug_mode", False)
        initial_state["dry_run"] = self.config.get("dry_run", False)
        initial_state["max_retries"] = self.config.get("max_retries", 3)
        
        # Log workflow start
        if self.client:
            self.client.create_run(
                name="workflow_start",
                run_type="chain",
                inputs={
                    "ticket_id": jira_ticket.get("ticket_id"),
                    "ticket_type": jira_ticket.get("ticket_type"),
                    "operation_type": jira_ticket.get("operation_type"),
                    "affected_tables": jira_ticket.get("affected_tables"),
                    "dry_run": initial_state["dry_run"],
                    "project": self.langsmith.project_name
                }
            )
        
        try:
            # Execute workflow
            config = {"configurable": {"thread_id": initial_state["workflow_id"]}}
            final_state = await self.app.ainvoke(initial_state, config)
            
            logger.info(f"Workflow completed with status: {final_state['status']}")
            return final_state
            
        except Exception as e:
            logger.error(f"Workflow execution failed: {str(e)}")
            error_state = StateManager.update_status(initial_state, WorkflowStatus.FAILED, str(e))
            
            # Log final error
            if self.client:
                self.client.create_run(
                    name="workflow_fatal_error",
                    run_type="chain",
                    error=str(e),
                    inputs={"workflow_id": initial_state["workflow_id"]}
                )
            
            return error_state