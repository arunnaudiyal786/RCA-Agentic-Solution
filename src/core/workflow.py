"""
Main workflow orchestration using LangGraph
Defines the complete agent workflow with human-in-the-loop capabilities
"""

import asyncio
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import logging

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langsmith import traceable

from .state import AgentState, StateManager, WorkflowStatus
from ..agents.planning_agent import PlanningAgent
from ..agents.csv_inspector_agent import CSVInspectorAgent
from ..agents.execution_agent import ExecutionAgent
from ..agents.validation_agent import ValidationAgent
from ..utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)

class CSVResearchWorkflow:
    """Main workflow orchestration class using LangGraph"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.setup_logging()
        
        # Initialize agents
        self.planning_agent = PlanningAgent(config)
        self.csv_inspector = CSVInspectorAgent(config)
        self.execution_agent = ExecutionAgent(config)
        self.validation_agent = ValidationAgent(config)
        
        # Setup LangGraph workflow
        self.workflow = self._build_workflow()
        self.memory = MemorySaver()
        self.app = self.workflow.compile(checkpointer=self.memory)
        
    def setup_logging(self):
        """Setup logging configuration"""
        setup_logging(
            level=self.config.get("log_level", "INFO"),
            log_dir=self.config.get("logs_dir", "./logs")
        )
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow with all agents and decision points"""
        
        workflow = StateGraph(AgentState)
        
        # Add a startup node to initialize state
        workflow.add_node("startup", self._startup_node)
        
        # Add agent nodes
        workflow.add_node("planning", self._planning_node)
        # workflow.add_node("csv_inspection", self._csv_inspection_node)
        # workflow.add_node("human_approval", self._human_approval_node)
        # workflow.add_node("execution", self._execution_node)
        # workflow.add_node("validation", self._validation_node)
        workflow.add_node("completion", self._completion_node)
        # workflow.add_node("error_handler", self._error_handler_node)
        
        # Define workflow edges
        workflow.set_entry_point("startup")
        workflow.add_edge("startup", "planning")
        
        # Planning -> Completion (simplified)
        workflow.add_edge("planning", "completion")
        
        # # Planning -> CSV Inspection (always)
        # workflow.add_edge("planning", "csv_inspection")
        
        # # CSV Inspection -> Human Approval or Error
        # workflow.add_conditional_edges(
        #     "csv_inspection",
        #     self._should_proceed_to_approval,
        #     {
        #         "approve": "human_approval",
        #         "error": "error_handler"
        #     }
        # )
        
        # # Human Approval -> Execution, Planning (revise), or End (reject)
        # workflow.add_conditional_edges(
        #     "human_approval",
        #     self._process_human_decision,
        #     {
        #         "execute": "execution",
        #         "revise": "planning",
        #         "reject": "completion"
        #     }
        # )
        
        # # Execution -> Validation or Error
        # workflow.add_conditional_edges(
        #     "execution",
        #     self._should_proceed_to_validation,
        #     {
        #         "validate": "validation",
        #         "error": "error_handler"
        #     }
        # )
        
        # # Validation -> Completion or Error
        # workflow.add_conditional_edges(
        #     "validation",
        #     self._should_complete_workflow,
        #     {
        #         "complete": "completion",
        #         "retry": "execution",
        #         "error": "error_handler"
        #     }
        # )
        
        # Terminal nodes
        workflow.add_edge("completion", END)
        # workflow.add_edge("error_handler", END)
        
        return workflow
    
    @traceable
    async def _startup_node(self, state: AgentState) -> AgentState:
        """Initialize the workflow state with required fields"""
        logger.info("Initializing workflow state")
        
        # Initialize all required fields
        state['workflow_id'] = str(uuid.uuid4())
        state['created_at'] = datetime.now()
        state['updated_at'] = datetime.now()
        state['status'] = WorkflowStatus.INITIALIZED
        state['agent_performance'] = {}
        state['execution_results'] = []
        state['approval_required'] = self.config.get("require_human_approval", True)
        
        # Load default data if missing (for LangGraph Studio compatibility)
        if 'jira_ticket' not in state or state['jira_ticket'] is None:
            state['jira_ticket'] = await self._load_sample_ticket()
        if 'csv_metadata' not in state or state['csv_metadata'] is None:
            state['csv_metadata'] = await self._load_csv_metadata()
        if 'business_rules' not in state or state['business_rules'] is None:
            state['business_rules'] = await self._load_business_rules()
        
        logger.info(f"Workflow state initialized with ID: {state['workflow_id']}")
        return state
    
    @traceable
    async def _planning_node(self, state: AgentState) -> AgentState:
        """Execute planning agent"""
        logger.info(f"Starting planning phase for workflow {state['workflow_id']}")
        
        try:
            state = StateManager.update_status(state, WorkflowStatus.PLANNING)
            
            start_time = datetime.now()
            
            # Execute planning agent
            updated_state = await self.planning_agent.execute(state)
            
            # Track performance
            execution_time = (datetime.now() - start_time).total_seconds()
            StateManager.track_agent_performance(updated_state, "planning_agent", execution_time)
            
            logger.info("Planning phase completed successfully")
            return updated_state
            
        except Exception as e:
            logger.error(f"Planning phase failed: {str(e)}")
            return StateManager.update_status(state, WorkflowStatus.FAILED, str(e))
    
    @traceable
    async def _csv_inspection_node(self, state: AgentState) -> AgentState:
        """Execute CSV inspection"""
        logger.info("Starting CSV inspection phase")
        
        try:
            start_time = datetime.now()
            
            # Execute CSV inspection for all target tables
            updated_state = await self.csv_inspector.execute(state)
            
            # Track performance
            execution_time = (datetime.now() - start_time).total_seconds()
            StateManager.track_agent_performance(updated_state, "csv_inspector", execution_time)
            
            logger.info("CSV inspection phase completed successfully")
            return updated_state
            
        except Exception as e:
            logger.error(f"CSV inspection failed: {str(e)}")
            return StateManager.update_status(state, WorkflowStatus.FAILED, str(e))
    
    @traceable
    async def _human_approval_node(self, state: AgentState) -> AgentState:
        """Handle human approval process"""
        logger.info("Awaiting human approval")
        
        try:
            state = StateManager.update_status(state, WorkflowStatus.AWAITING_APPROVAL)
            
            # Set approval timeout
            timeout_minutes = self.config.get("approval_timeout_minutes", 60)
            state["approval_timeout"] = datetime.now() + timedelta(minutes=timeout_minutes)
            
            # In a real implementation, this would trigger notifications
            # and wait for human input through a UI or API
            await self._request_human_approval(state)
            
            return state
            
        except Exception as e:
            logger.error(f"Human approval process failed: {str(e)}")
            return StateManager.update_status(state, WorkflowStatus.FAILED, str(e))
    
    @traceable
    async def _execution_node(self, state: AgentState) -> AgentState:
        """Execute the approved plan"""
        logger.info("Starting execution phase")
        
        try:
            state = StateManager.update_status(state, WorkflowStatus.EXECUTING)
            
            start_time = datetime.now()
            
            # Execute the resolution plan
            updated_state = await self.execution_agent.execute(state)
            
            # Track performance
            execution_time = (datetime.now() - start_time).total_seconds()
            StateManager.track_agent_performance(updated_state, "execution_agent", execution_time)
            
            logger.info("Execution phase completed successfully")
            return updated_state
            
        except Exception as e:
            logger.error(f"Execution phase failed: {str(e)}")
            return StateManager.update_status(state, WorkflowStatus.FAILED, str(e))
    
    @traceable
    async def _validation_node(self, state: AgentState) -> AgentState:
        """Validate the execution results"""
        logger.info("Starting validation phase")
        
        try:
            state = StateManager.update_status(state, WorkflowStatus.VALIDATING)
            
            start_time = datetime.now()
            
            # Execute validation
            updated_state = await self.validation_agent.execute(state)
            
            # Track performance
            execution_time = (datetime.now() - start_time).total_seconds()
            StateManager.track_agent_performance(updated_state, "validation_agent", execution_time)
            
            logger.info("Validation phase completed successfully")
            return updated_state
            
        except Exception as e:
            logger.error(f"Validation phase failed: {str(e)}")
            return StateManager.update_status(state, WorkflowStatus.FAILED, str(e))
    
    @traceable
    async def _completion_node(self, state: AgentState) -> AgentState:
        """Handle workflow completion"""
        logger.info("Workflow completed")
        
        state = StateManager.update_status(state, WorkflowStatus.COMPLETED)
        
        # Generate final report
        summary = StateManager.get_workflow_summary(state)
        logger.info(f"Workflow summary: {summary}")
        
        return state
    
    @traceable
    async def _error_handler_node(self, state: AgentState) -> AgentState:
        """Handle workflow errors and cleanup"""
        logger.error(f"Workflow error: {state.get('error_message', 'Unknown error')}")
        
        # Attempt cleanup and rollback if needed
        if state.get("backup_locations"):
            logger.info("Attempting rollback due to error")
            # In a real implementation, this would restore from backups
        
        return StateManager.update_status(state, WorkflowStatus.FAILED)
    
    # Decision functions for conditional edges
    
    def _should_proceed_to_approval(self, state: AgentState) -> str:
        """Determine if workflow should proceed to human approval"""
        if state["status"] == WorkflowStatus.FAILED:
            return "error"
        return "approve"
    
    def _process_human_decision(self, state: AgentState) -> str:
        """Process human approval decision"""
        if not state.get("human_feedback"):
            # In a real scenario, this would wait for human input
            return "execute"  # Default for demo
        
        action = state["human_feedback"]["action"]
        if action == "approve":
            return "execute"
        elif action == "reject":
            return "reject"
        else:  # modify
            return "revise"
    
    def _should_proceed_to_validation(self, state: AgentState) -> str:
        """Determine if execution succeeded and should proceed to validation"""
        if state["status"] == WorkflowStatus.FAILED:
            return "error"
        return "validate"
    
    def _should_complete_workflow(self, state: AgentState) -> str:
        """Determine final workflow outcome"""
        if state["status"] == WorkflowStatus.FAILED:
            return "error"
        
        # Check if validation passed
        final_validation = state.get("final_verification")
        if final_validation and not final_validation["is_valid"]:
            # Check if we should retry
            if state["retry_count"] < state["max_retries"]:
                state["retry_count"] += 1
                return "retry"
            else:
                return "error"
        
        return "complete"
    
    # Helper methods
    
    async def _load_sample_ticket(self) -> Dict[str, Any]:
        """Load sample Jira ticket data"""
        import json
        from pathlib import Path
        
        try:
            sample_file = Path("data/sample_ticket.json")
            if sample_file.exists():
                with open(sample_file, 'r') as f:
                    return json.load(f)
            else:
                # Fallback sample data
                return {
                    "ticket_id": "CSV-101",
                    "summary": "Add new employee John Doe to Marketing team",
                    "description": "New hire John Doe needs to be added to the employee database",
                    "ticket_type": "Data Update",
                    "priority": "Medium",
                    "status": "Open",
                    "created_date": "2024-09-02 10:30:00",
                    "reporter": "hr-team@company.com",
                    "affected_tables": "employees",
                    "operation_type": "INSERT"
                }
        except Exception as e:
            logger.warning(f"Failed to load sample ticket: {str(e)}")
            return {
                "ticket_id": "CSV-101",
                "summary": "Sample ticket for testing",
                "description": "This is a sample ticket for testing the workflow",
                "ticket_type": "Data Update",
                "priority": "Medium",
                "status": "Open",
                "affected_tables": "employees"
            }
    
    async def _load_csv_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Load CSV metadata/schemas"""
        import json
        from pathlib import Path
        
        try:
            metadata_file = Path("data/metadata/csv_schemas.json")
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    return json.load(f)
            else:
                # Fallback minimal metadata
                return {
                    "employees": {
                        "table_name": "employees",
                        "primary_key": "employee_id",
                        "columns": {
                            "employee_id": {"type": "string", "required": True},
                            "name": {"type": "string", "required": True},
                            "email": {"type": "string", "required": True}
                        }
                    }
                }
        except Exception as e:
            logger.warning(f"Failed to load CSV metadata: {str(e)}")
            return {}
    
    async def _load_business_rules(self) -> Dict[str, Any]:
        """Load business rules"""
        import json
        from pathlib import Path
        
        try:
            rules_file = Path("data/metadata/business_rules.json")
            if rules_file.exists():
                with open(rules_file, 'r') as f:
                    return json.load(f)
            else:
                # Fallback minimal rules
                return {
                    "data_quality_rules": [],
                    "cross_table_rules": [],
                    "validation_settings": {
                        "max_acceptable_error_rate": 0.05,
                        "require_referential_integrity": True
                    }
                }
        except Exception as e:
            logger.warning(f"Failed to load business rules: {str(e)}")
            return {
                "data_quality_rules": [],
                "cross_table_rules": [],
                "validation_settings": {}
            }
    
    async def _request_human_approval(self, state: AgentState):
        """Request human approval (placeholder for UI integration)"""
        # In a real implementation, this would:
        # 1. Send notification to relevant stakeholders
        # 2. Create approval request in UI/database
        # 3. Wait for human input
        # 4. Update state with feedback
        
        logger.info("Human approval requested - waiting for input...")
        
        # For demo purposes, we'll simulate approval after a short delay
        if not self.config.get("require_human_approval", True):
            await asyncio.sleep(1)  # Simulate processing time
            from .state import HumanFeedback
            state["human_feedback"] = HumanFeedback(
                feedback_id=str(datetime.now().timestamp()),
                timestamp=datetime.now(),
                action="approve",
                comments="Auto-approved for demo",
                modifications={},
                approved_by="system"
            )
    
    # Public API methods
    
    @traceable
    async def execute_workflow(self, 
                             jira_ticket: Dict[str, Any],
                             csv_metadata: Dict[str, Dict[str, Any]],
                             business_rules: Dict[str, Any],
                             config_override: Optional[Dict[str, Any]] = None) -> AgentState:
        """Execute the complete workflow for a Jira ticket"""
        
        # Apply config overrides
        if config_override:
            self.config.update(config_override)
        
        # Create initial state
        initial_state = StateManager.create_initial_state(
            jira_ticket=jira_ticket,
            csv_metadata=csv_metadata,
            business_rules=business_rules
        )
        
        # Apply configuration to state
        initial_state["debug_mode"] = self.config.get("debug_mode", False)
        initial_state["dry_run"] = self.config.get("dry_run", False)
        initial_state["max_retries"] = self.config.get("max_retries", 3)
        
        logger.info(f"Starting workflow execution for ticket {jira_ticket.get('ticket_id', 'unknown')}")
        
        try:
            # Execute workflow
            config = {"configurable": {"thread_id": initial_state["workflow_id"]}}
            final_state = await self.app.ainvoke(initial_state, config)
            
            logger.info(f"Workflow completed with status: {final_state['status']}")
            return final_state
            
        except Exception as e:
            logger.error(f"Workflow execution failed: {str(e)}")
            error_state = StateManager.update_status(initial_state, WorkflowStatus.FAILED, str(e))
            return error_state
    
    async def get_workflow_status(self, workflow_id: str) -> Optional[AgentState]:
        """Get current status of a workflow"""
        try:
            config = {"configurable": {"thread_id": workflow_id}}
            # In a real implementation, this would retrieve from checkpointer
            return None  # Placeholder
        except Exception as e:
            logger.error(f"Failed to get workflow status: {str(e)}")
            return None
    
    def get_workflow_graph(self) -> str:
        """Get visual representation of the workflow graph"""
        try:
            compiled_graph = self.workflow.compile()
            return str(compiled_graph.get_graph().draw_ascii())
        except Exception as e:
            logger.warning(f"Could not generate graph visualization: {str(e)}")
            return "Graph visualization not available"

# Factory function for creating workflow instances
def create_workflow(config: Dict[str, Any]) -> CSVResearchWorkflow:
    """Create a new workflow instance with the given configuration"""
    return CSVResearchWorkflow(config)