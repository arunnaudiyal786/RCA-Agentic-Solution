"""
Custom evaluators for CSV Research Agent workflow
"""

from langsmith.evaluation import evaluator
from langsmith.schemas import Run, Example

@evaluator
def plan_quality_evaluator(run: Run, example: Example) -> dict:
    """Evaluate the quality of generated resolution plans"""
    
    outputs = run.outputs or {}
    plan = outputs.get("resolution_plan", {})
    
    if not plan:
        return {"key": "plan_quality", "score": 0, "comment": "No plan generated"}
    
    score = 0
    comments = []
    
    # Check plan completeness
    if plan.get("steps"):
        score += 0.3
        comments.append("Plan has execution steps")
    
    if plan.get("confidence_score", 0) > 0.7:
        score += 0.2
        comments.append("High confidence plan")
    
    if plan.get("risks"):
        score += 0.2
        comments.append("Risks identified")
    
    if plan.get("rollback_strategy"):
        score += 0.2
        comments.append("Rollback strategy included")
    
    if len(plan.get("steps", [])) >= 1:
        score += 0.1
        comments.append("Reasonable step count")
    
    return {
        "key": "plan_quality",
        "score": min(score, 1.0),
        "comment": "; ".join(comments)
    }

@evaluator  
def data_safety_evaluator(run: Run, example: Example) -> dict:
    """Evaluate data safety measures in execution"""
    
    outputs = run.outputs or {}
    execution_results = outputs.get("execution_results", [])
    
    if not execution_results:
        return {"key": "data_safety", "score": 1.0, "comment": "No execution performed"}
    
    score = 1.0
    safety_issues = []
    
    for result in execution_results:
        # Check for backups
        if not result.get("backup_path") and not outputs.get("dry_run", False):
            score -= 0.3
            safety_issues.append("Missing backup")
        
        # Check for reasonable record counts
        records_affected = result.get("records_affected", 0)
        if records_affected > 1000:
            score -= 0.2
            safety_issues.append("High record count without verification")
        
        # Check execution time (potential runaway operations)
        exec_time = result.get("execution_time", 0)
        if exec_time > 300:  # 5 minutes
            score -= 0.1
            safety_issues.append("Long execution time")
    
    comment = "Safe execution" if not safety_issues else f"Issues: {'; '.join(safety_issues)}"
    
    return {
        "key": "data_safety",
        "score": max(score, 0.0),
        "comment": comment
    }

@evaluator
def validation_completeness_evaluator(run: Run, example: Example) -> dict:
    """Evaluate completeness of validation checks"""
    
    outputs = run.outputs or {}
    validation = outputs.get("final_verification", {})
    
    if not validation:
        return {"key": "validation_completeness", "score": 0, "comment": "No validation performed"}
    
    details = validation.get("details", {})
    checks_performed = details.get("validation_checks_performed", [])
    
    expected_checks = ["execution_success", "data_integrity", "business_rules"]
    score = len([check for check in expected_checks if check in checks_performed]) / len(expected_checks)
    
    return {
        "key": "validation_completeness", 
        "score": score,
        "comment": f"Performed {len(checks_performed)} validation checks"
    }

# Usage example and setup
def setup_langsmith_evaluation(client: Client, dataset_name: str = "csv_agent_test_cases"):
    """Setup evaluation dataset and experiments"""
    
    # Create test cases
    test_cases = [
        {
            "inputs": {
                "jira_ticket": {
                    "ticket_id": "CSV-TEST-001",
                    "summary": "Add new employee",
                    "operation_type": "INSERT"
                }
            },
            "outputs": {
                "expected_status": "COMPLETED",
                "expected_validation": True
            }
        }
        # Add more test cases
    ]
    
    # Create dataset
    try:
        dataset = client.create_dataset(dataset_name, description="CSV Research Agent test cases")
        
        # Add examples to dataset
        for case in test_cases:
            client.create_example(
                inputs=case["inputs"],
                outputs=case["outputs"],
                dataset_id=dataset.id
            )
            
        print(f"✅ Created evaluation dataset: {dataset_name}")
        return dataset
        
    except Exception as e:
        print(f"Dataset creation failed: {str(e)}")
        return None

# Main integration setup function
def setup_langsmith_integration(config: Dict[str, Any]) -> LangSmithEnhancedWorkflow:
    """Setup complete LangSmith integration"""
    
    # Create enhanced workflow
    workflow = LangSmithEnhancedWorkflow(config)
    
    # Setup evaluation if client is available
    if workflow.client:
        dataset = setup_langsmith_evaluation(workflow.client)
        if dataset:
            print("✅ LangSmith evaluation setup complete")
    
    return workflow