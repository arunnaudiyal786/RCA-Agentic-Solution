#!/usr/bin/env python3
"""
Run Workflow Script
Executes the CSV Research Agent workflow with proper setup and monitoring
"""

import asyncio
import json
import sys
from pathlib import Path
from datetime import datetime
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))

from config import settings
from src.core.workflow import create_workflow
from src.core.state import WorkflowStatus, StateManager
from src.utils.logging_utils import setup_logging

# Setup logging
setup_logging(level=settings.log_level, log_dir=settings.logs_dir)
logger = logging.getLogger(__name__)

async def main():
    """Main workflow execution function"""
    
    print("🚀 CSV Research Agent - Starting Workflow Execution")
    print("=" * 60)
    
    try:
        # Load required data files
        print("📁 Loading data files...")
        
        # Load sample Jira ticket
        sample_ticket_path = settings.data_dir / "sample_ticket.json"
        if not sample_ticket_path.exists():
            print("❌ Error: sample_ticket.json not found")
            print("   Please run: python scripts/generate_synthetic_data.py")
            return
        
        with open(sample_ticket_path, "r") as f:
            jira_ticket = json.load(f)
        print(f"✅ Loaded Jira ticket: {jira_ticket.get('ticket_id')}")
        
        # Load CSV metadata
        metadata_path = settings.metadata_dir / "csv_schemas.json"
        with open(metadata_path, "r") as f:
            csv_metadata = json.load(f)
        print(f"✅ Loaded metadata for {len(csv_metadata)} CSV files")
        
        # Load business rules
        rules_path = settings.metadata_dir / "business_rules.json"
        with open(rules_path, "r") as f:
            business_rules = json.load(f)
        print(f"✅ Loaded {len(business_rules.get('cross_table_rules', []))} business rules")
        
        # Create workflow configuration
        config = {
            "debug_mode": True,
            "dry_run": False,  # Set to True for safe testing
            "require_human_approval": False,  # Set to True for production
            "approval_timeout_minutes": 30,
            "max_retries": 3
        }
        
        print("\n⚙️  Workflow Configuration:")
        for key, value in config.items():
            print(f"   {key}: {value}")
        
        # Create and configure workflow
        print("\n🔧 Creating workflow instance...")
        workflow = create_workflow(config)
        
        # Display workflow graph
        print("\n📊 Workflow Graph:")
        print(workflow.get_workflow_graph())
        
        # Execute workflow
        print("\n🎯 Executing workflow...")
        start_time = datetime.now()
        
        final_state = await workflow.execute_workflow(
            jira_ticket=jira_ticket,
            csv_metadata=csv_metadata,
            business_rules=business_rules,
            config_override=config
        )
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Display results
        print("\n" + "=" * 60)
        print("📊 WORKFLOW EXECUTION RESULTS")
        print("=" * 60)
        
        # Status
        status = final_state["status"]
        status_icon = "✅" if status == WorkflowStatus.COMPLETED else "❌"
        print(f"{status_icon} Status: {status.value.upper()}")
        
        # Basic metrics
        print(f"⏱️  Duration: {duration:.2f} seconds")
        print(f"🆔 Workflow ID: {final_state['workflow_id']}")
        
        # Execution summary
        summary = StateManager.get_workflow_summary(final_state)
        print(f"📈 Plan Confidence: {summary.get('plan_confidence', 0):.1%}")
        print(f"📝 Records Affected: {summary.get('total_records_affected', 0)}")
        
        execution_progress = summary.get('execution_progress', {})
        total_steps = execution_progress.get('total_steps', 0)
        completed_steps = execution_progress.get('completed_steps', 0)
        print(f"✔️  Steps Completed: {completed_steps}/{total_steps}")
        
        # Error details if failed
        if final_state.get("error_message"):
            print(f"❌ Error: {final_state['error_message']}")
        
        # Performance metrics
        if final_state.get("agent_performance"):
            print("\n🏃 Agent Performance:")
            for agent, time_taken in final_state["agent_performance"].items():
                print(f"   {agent}: {time_taken:.2f}s")
        
        # Plan details if available
        if final_state.get("resolution_plan"):
            plan = final_state["resolution_plan"]
            print(f"\n📋 Resolution Plan:")
            print(f"   Summary: {plan['summary']}")
            print(f"   Steps: {len(plan['steps'])}")
            print(f"   Risks: {len(plan.get('risks', []))}")
            print(f"   Estimated Duration: {plan.get('estimated_duration', 0)} minutes")
        
        # Execution results
        if final_state.get("execution_results"):
            print(f"\n🔧 Execution Results:")
            for result in final_state["execution_results"]:
                success_icon = "✅" if result["success"] else "❌"
                print(f"   {success_icon} {result['step_id']}: {result.get('records_affected', 0)} records")
        
        # Validation results
        if final_state.get("final_verification"):
            validation = final_state["final_verification"]
            validation_icon = "✅" if validation["is_valid"] else "❌"
            print(f"\n🔍 Validation: {validation_icon}")
            if validation.get("errors"):
                print(f"   Errors: {len(validation['errors'])}")
            if validation.get("warnings"):
                print(f"   Warnings: {len(validation['warnings'])}")
        
        # Save detailed results
        results_file = settings.logs_dir / f"workflow_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Convert state to JSON-serializable format
        json_state = _serialize_state_for_json(final_state)
        
        with open(results_file, "w") as f:
            json.dump(json_state, f, indent=2)
        
        print(f"\n💾 Detailed results saved to: {results_file}")
        
        # Success/failure message
        if status == WorkflowStatus.COMPLETED:
            print("\n🎉 Workflow completed successfully!")
            print("   Check the CSV files for applied changes.")
        else:
            print("\n💔 Workflow execution failed.")
            print("   Check the logs for detailed error information.")
            
        return final_state
        
    except FileNotFoundError as e:
        print(f"❌ Error: Required file not found: {e.filename}")
        print("   Please run: python scripts/generate_synthetic_data.py")
    except Exception as e:
        logger.exception("Unexpected error during workflow execution")
        print(f"💥 Unexpected error: {str(e)}")
        print("   Check the logs for detailed error information.")

def _serialize_state_for_json(state: dict) -> dict:
    """Convert state to JSON-serializable format"""
    
    json_state = {}
    
    for key, value in state.items():
        try:
            if isinstance(value, datetime):
                json_state[key] = value.isoformat()
            elif hasattr(value, '__dict__'):  # Enum or custom object
                if hasattr(value, 'value'):  # Enum
                    json_state[key] = value.value
                else:
                    json_state[key] = str(value)
            elif isinstance(value, (dict, list, str, int, float, bool)) or value is None:
                json_state[key] = value
            else:
                json_state[key] = str(value)
        except Exception:
            json_state[key] = f"<non-serializable: {type(value).__name__}>"
    
    return json_state

if __name__ == "__main__":
    asyncio.run(main())