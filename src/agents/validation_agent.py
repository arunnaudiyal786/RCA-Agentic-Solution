"""
Validation Agent - Validates execution results and data integrity
Ensures all changes were applied correctly and maintain data quality
"""

import asyncio
import logging
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime
from pathlib import Path

from langsmith import traceable

from .base_agent import BaseAgent, track_performance, requires_state_fields
from ..core.state import AgentState, ValidationResult, ExecutionResult
from ..services.csv_service import CSVService
from ..utils.validation_utils import ValidationUtils

logger = logging.getLogger(__name__)

class ValidationAgent(BaseAgent):
    """Agent that validates execution results and data integrity"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.csv_service = CSVService(config)
        self.validation_utils = ValidationUtils()
        
        # Configuration
        self.comprehensive_validation = config.get("comprehensive_validation", True)
        self.validation_timeout = config.get("validation_timeout_seconds", 300)
    
    @traceable
    @requires_state_fields("execution_results")
    async def execute(self, state: AgentState) -> AgentState:
        """Validate execution results and data integrity"""
        logger.info("Validation agent starting comprehensive validation")
        
        try:
            execution_results = state.get("execution_results", [])
            
            if not execution_results:
                logger.warning("No execution results to validate")
                # Set a default successful validation for empty results
                state["final_verification"] = ValidationResult(
                    is_valid=True,
                    errors=[],
                    warnings=["No execution results found to validate"],
                    details={"validation_type": "empty_results", "timestamp": datetime.now().isoformat()}
                )
                return state
            
            # Create checkpoint
            state = self.create_checkpoint(state, "validation_start")
            
            # Perform comprehensive validation
            validation_result = await self._perform_comprehensive_validation(
                execution_results, 
                state
            )
            
            # Update state with final verification
            state["final_verification"] = validation_result
            
            # Log results
            if validation_result["is_valid"]:
                logger.info(f"Validation completed successfully - all checks passed")
                logger.info(f"Validated {len(execution_results)} execution results")
            else:
                logger.warning(f"Validation failed with {len(validation_result['errors'])} errors")
                for error in validation_result["errors"][:3]:  # Log first 3 errors
                    logger.error(f"Validation error: {error}")
            
            # Create final checkpoint
            state = self.create_checkpoint(state, "validation_complete")
            
            return state
            
        except Exception as e:
            logger.error(f"Validation agent failed: {str(e)}")
            return self.handle_error(state, e, "validation")
    
    @traceable
    @track_performance("comprehensive_validation")
    async def _perform_comprehensive_validation(self, 
                                              execution_results: List[ExecutionResult], 
                                              state: AgentState) -> ValidationResult:
        """Perform comprehensive validation of all execution results"""
        
        errors = []
        warnings = []
        details = {
            "validation_timestamp": datetime.now().isoformat(),
            "validation_type": "comprehensive",
            "total_steps_validated": len(execution_results),
            "validation_checks_performed": []
        }
        
        try:
            # 1. Validate execution success status
            logger.info("Step 1: Validating execution success status")
            success_errors = await self._validate_execution_success(execution_results)
            errors.extend(success_errors)
            details["validation_checks_performed"].append("execution_success")
            
            # 2. Validate data integrity
            if self.comprehensive_validation:
                logger.info("Step 2: Validating data integrity")
                integrity_results = await self._validate_data_integrity(execution_results, state)
                errors.extend(integrity_results.get("errors", []))
                warnings.extend(integrity_results.get("warnings", []))
                details["data_integrity"] = integrity_results.get("summary", {})
                details["validation_checks_performed"].append("data_integrity")
            
            # 3. Validate business rules compliance
            logger.info("Step 3: Validating business rules compliance")
            business_rule_results = await self._validate_business_rules(execution_results, state)
            errors.extend(business_rule_results.get("errors", []))
            warnings.extend(business_rule_results.get("warnings", []))
            details["business_rules"] = business_rule_results.get("summary", {})
            details["validation_checks_performed"].append("business_rules")
            
            # 4. Validate cross-table consistency
            if len(execution_results) > 1 or self._involves_multiple_tables(execution_results):
                logger.info("Step 4: Validating cross-table consistency")
                consistency_results = await self._validate_cross_table_consistency(execution_results, state)
                errors.extend(consistency_results.get("errors", []))
                warnings.extend(consistency_results.get("warnings", []))
                details["cross_table_consistency"] = consistency_results.get("summary", {})
                details["validation_checks_performed"].append("cross_table_consistency")
            
            # 5. Validate expected outcomes
            logger.info("Step 5: Validating expected outcomes")
            outcome_results = await self._validate_expected_outcomes(execution_results, state)
            errors.extend(outcome_results.get("errors", []))
            warnings.extend(outcome_results.get("warnings", []))
            details["expected_outcomes"] = outcome_results.get("summary", {})
            details["validation_checks_performed"].append("expected_outcomes")
            
            # 6. Performance and efficiency validation
            logger.info("Step 6: Validating performance metrics")
            performance_results = self._validate_performance_metrics(execution_results)
            warnings.extend(performance_results.get("warnings", []))
            details["performance_metrics"] = performance_results.get("summary", {})
            details["validation_checks_performed"].append("performance_metrics")
            
            # Calculate overall validation statistics
            details["validation_summary"] = {
                "total_errors": len(errors),
                "total_warnings": len(warnings),
                "successful_steps": sum(1 for r in execution_results if r["success"]),
                "failed_steps": sum(1 for r in execution_results if not r["success"]),
                "total_records_affected": sum(r.get("records_affected", 0) for r in execution_results),
                "total_execution_time": sum(r.get("execution_time", 0) for r in execution_results)
            }
            
        except Exception as e:
            logger.error(f"Validation process encountered error: {str(e)}")
            errors.append(f"Validation process error: {str(e)}")
            details["validation_error"] = str(e)
        
        # Determine overall validation result
        is_valid = len(errors) == 0
        
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            details=details
        )
    
    async def _validate_execution_success(self, execution_results: List[ExecutionResult]) -> List[str]:
        """Validate that all execution steps completed successfully"""
        
        errors = []
        
        for result in execution_results:
            step_id = result.get("step_id", "unknown")
            
            if not result.get("success", False):
                error_msg = result.get("error_message", "Unknown error")
                errors.append(f"Step {step_id} failed: {error_msg}")
            
            # Check for reasonable execution time
            execution_time = result.get("execution_time", 0)
            if execution_time > 300:  # 5 minutes
                errors.append(f"Step {step_id} took unusually long: {execution_time:.1f} seconds")
            
            # Check for negative records affected
            records_affected = result.get("records_affected", 0)
            if records_affected < 0:
                errors.append(f"Step {step_id} reported negative records affected: {records_affected}")
        
        return errors
    
    async def _validate_data_integrity(self, 
                                     execution_results: List[ExecutionResult], 
                                     state: AgentState) -> Dict[str, Any]:
        """Validate data integrity after changes"""
        
        errors = []
        warnings = []
        summary = {}
        
        try:
            # Get list of affected tables
            affected_tables = set()
            for result in execution_results:
                changes_summary = result.get("changes_summary", {})
                table = changes_summary.get("table")
                if table:
                    affected_tables.add(table)
            
            summary["affected_tables"] = list(affected_tables)
            summary["tables_validated"] = 0
            
            # Validate each affected table
            for table_name in affected_tables:
                table_validation = await self._validate_table_integrity(table_name, state)
                
                if table_validation:
                    summary["tables_validated"] += 1
                    errors.extend(table_validation.get("errors", []))
                    warnings.extend(table_validation.get("warnings", []))
                    summary[f"{table_name}_validation"] = table_validation.get("summary", {})
        
        except Exception as e:
            errors.append(f"Data integrity validation failed: {str(e)}")
        
        return {
            "errors": errors,
            "warnings": warnings,
            "summary": summary
        }
    
    async def _validate_table_integrity(self, table_name: str, state: AgentState) -> Optional[Dict[str, Any]]:
        """Validate integrity of a specific table"""
        
        errors = []
        warnings = []
        summary = {}
        
        try:
            # Get table metadata
            table_metadata = state.get("csv_metadata", {}).get(table_name, {})
            
            if not table_metadata:
                warnings.append(f"No metadata available for table {table_name}")
                return None
            
            # Load current table data
            csv_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{table_name}.csv"
            
            if not csv_file.exists():
                errors.append(f"Table file {table_name}.csv not found")
                return {"errors": errors, "warnings": warnings, "summary": summary}
            
            df = await self.csv_service.read_csv(csv_file)
            summary["current_record_count"] = len(df)
            
            # Perform validation checks
            column_definitions = table_metadata.get("columns", {})
            
            # 1. Data type validation
            type_validation = self.validation_utils.validate_data_types(df, column_definitions)
            type_errors = [v["message"] for v in type_validation if v["severity"] == "error"]
            type_warnings = [v["message"] for v in type_validation if v["severity"] == "warning"]
            errors.extend(type_errors)
            warnings.extend(type_warnings)
            
            # 2. Required field validation  
            required_validation = self.validation_utils.validate_required_fields(df, column_definitions)
            required_errors = [v["message"] for v in required_validation if v.get("severity") == "error"]
            errors.extend(required_errors)
            
            # 3. Uniqueness validation
            primary_key = table_metadata.get("primary_key")
            if primary_key:
                uniqueness_validation = self.validation_utils.validate_uniqueness(df, [primary_key])
                uniqueness_errors = [v["message"] for v in uniqueness_validation if v.get("severity") == "error"]
                errors.extend(uniqueness_errors)
            
            # 4. Data quality score
            all_validation_results = type_validation + required_validation + uniqueness_validation
            quality_assessment = self.validation_utils.calculate_data_quality_score(all_validation_results)
            summary["data_quality_score"] = quality_assessment["overall_score"]
            summary["data_quality_grade"] = quality_assessment["grade"]
            
            if quality_assessment["overall_score"] < 80:
                warnings.append(f"Table {table_name} has low data quality score: {quality_assessment['overall_score']:.1f}")
            
        except Exception as e:
            errors.append(f"Failed to validate table {table_name}: {str(e)}")
        
        return {
            "errors": errors,
            "warnings": warnings,
            "summary": summary
        }
    
    async def _validate_business_rules(self, 
                                     execution_results: List[ExecutionResult], 
                                     state: AgentState) -> Dict[str, Any]:
        """Validate business rules compliance after changes"""
        
        errors = []
        warnings = []
        summary = {"rules_checked": 0, "rules_passed": 0, "rules_failed": 0}
        
        try:
            business_rules = state.get("business_rules", {})
            
            if not business_rules:
                warnings.append("No business rules defined for validation")
                return {"errors": errors, "warnings": warnings, "summary": summary}
            
            # Check cross-table rules
            cross_table_rules = business_rules.get("cross_table_rules", [])
            
            for rule in cross_table_rules:
                summary["rules_checked"] += 1
                
                try:
                    rule_result = await self._check_business_rule(rule, state)
                    
                    if rule_result["passed"]:
                        summary["rules_passed"] += 1
                    else:
                        summary["rules_failed"] += 1
                        errors.extend(rule_result["errors"])
                        warnings.extend(rule_result["warnings"])
                
                except Exception as e:
                    summary["rules_failed"] += 1
                    errors.append(f"Failed to check rule {rule.get('rule_id', 'unknown')}: {str(e)}")
            
            # Check data quality rules
            data_quality_rules = business_rules.get("data_quality_rules", [])
            
            for rule in data_quality_rules:
                summary["rules_checked"] += 1
                
                try:
                    rule_result = await self._check_data_quality_rule(rule, state)
                    
                    if rule_result["passed"]:
                        summary["rules_passed"] += 1
                    else:
                        summary["rules_failed"] += 1
                        errors.extend(rule_result["errors"])
                        warnings.extend(rule_result["warnings"])
                
                except Exception as e:
                    summary["rules_failed"] += 1
                    errors.append(f"Failed to check data quality rule {rule.get('rule_id', 'unknown')}: {str(e)}")
        
        except Exception as e:
            errors.append(f"Business rules validation failed: {str(e)}")
        
        return {
            "errors": errors,
            "warnings": warnings,
            "summary": summary
        }
    
    async def _check_business_rule(self, rule: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        """Check a specific business rule"""
        
        errors = []
        warnings = []
        passed = True
        
        rule_id = rule.get("rule_id", "unknown")
        condition = rule.get("condition", "")
        tables = rule.get("tables", [])
        
        # Simple implementation for common rule patterns
        if "IN" in condition and len(tables) >= 2:
            # Referential integrity check like "projects.project_manager IN employees.employee_id"
            try:
                # Parse condition
                parts = condition.split(" IN ")
                if len(parts) == 2:
                    left_part = parts[0].strip()
                    right_part = parts[1].strip()
                    
                    if "." in left_part and "." in right_part:
                        source_table, source_col = left_part.split(".", 1)
                        target_table, target_col = right_part.split(".", 1)
                        
                        # Load tables
                        source_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{source_table}.csv"
                        target_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{target_table}.csv"
                        
                        if source_file.exists() and target_file.exists():
                            source_df = await self.csv_service.read_csv(source_file)
                            target_df = await self.csv_service.read_csv(target_file)
                            
                            # Perform referential integrity check
                            integrity_results = self.validation_utils.validate_referential_integrity(
                                source_df, source_col, target_df, target_col
                            )
                            
                            if integrity_results:
                                passed = False
                                errors.extend([r["message"] for r in integrity_results])
                        else:
                            passed = False
                            errors.append(f"Rule {rule_id}: Required tables not found")
            except Exception as e:
                passed = False
                errors.append(f"Rule {rule_id}: Failed to check condition - {str(e)}")
        
        return {
            "passed": passed,
            "errors": errors,
            "warnings": warnings
        }
    
    async def _check_data_quality_rule(self, rule: Dict[str, Any], state: AgentState) -> Dict[str, Any]:
        """Check a data quality rule"""
        
        errors = []
        warnings = []
        passed = True
        
        rule_id = rule.get("rule_id", "unknown")
        rule_type = rule.get("rule_type", "")
        table_name = rule.get("table", "")
        
        if not table_name:
            return {"passed": False, "errors": [f"Rule {rule_id}: No table specified"], "warnings": []}
        
        try:
            # Load table
            csv_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{table_name}.csv"
            
            if not csv_file.exists():
                return {"passed": False, "errors": [f"Rule {rule_id}: Table {table_name} not found"], "warnings": []}
            
            df = await self.csv_service.read_csv(csv_file)
            
            if rule_type == "unique":
                column = rule.get("column", "")
                if column and column in df.columns:
                    duplicates = df[column].duplicated().sum()
                    if duplicates > 0:
                        passed = False
                        errors.append(f"Rule {rule_id}: {duplicates} duplicate values in {column}")
            
            elif rule_type == "date_range":
                condition = rule.get("condition", "")
                # Simple date range validation
                if ">" in condition:
                    try:
                        left, right = condition.split(">", 1)
                        left_col, right_col = left.strip(), right.strip()
                        
                        if left_col in df.columns and right_col in df.columns:
                            left_dates = pd.to_datetime(df[left_col], errors='coerce')
                            right_dates = pd.to_datetime(df[right_col], errors='coerce')
                            
                            violations = (left_dates <= right_dates) & left_dates.notna() & right_dates.notna()
                            violation_count = violations.sum()
                            
                            if violation_count > 0:
                                passed = False
                                errors.append(f"Rule {rule_id}: {violation_count} date range violations")
                    except Exception as e:
                        passed = False
                        errors.append(f"Rule {rule_id}: Failed to validate date range - {str(e)}")
        
        except Exception as e:
            passed = False
            errors.append(f"Rule {rule_id}: Validation failed - {str(e)}")
        
        return {
            "passed": passed,
            "errors": errors,
            "warnings": warnings
        }
    
    async def _validate_cross_table_consistency(self, 
                                              execution_results: List[ExecutionResult], 
                                              state: AgentState) -> Dict[str, Any]:
        """Validate consistency across multiple tables"""
        
        errors = []
        warnings = []
        summary = {"consistency_checks": 0, "issues_found": 0}
        
        try:
            # Get all affected tables
            affected_tables = set()
            for result in execution_results:
                changes_summary = result.get("changes_summary", {})
                table = changes_summary.get("table")
                if table:
                    affected_tables.add(table)
            
            if len(affected_tables) < 2:
                return {"errors": errors, "warnings": warnings, "summary": summary}
            
            # Check common consistency patterns
            if "employees" in affected_tables and "tasks" in affected_tables:
                summary["consistency_checks"] += 1
                consistency_result = await self._check_employee_task_consistency()
                if consistency_result["issues"]:
                    summary["issues_found"] += len(consistency_result["issues"])
                    errors.extend(consistency_result["issues"])
            
            if "projects" in affected_tables and "tasks" in affected_tables:
                summary["consistency_checks"] += 1
                consistency_result = await self._check_project_task_consistency()
                if consistency_result["issues"]:
                    summary["issues_found"] += len(consistency_result["issues"])
                    errors.extend(consistency_result["issues"])
        
        except Exception as e:
            errors.append(f"Cross-table consistency validation failed: {str(e)}")
        
        return {
            "errors": errors,
            "warnings": warnings,
            "summary": summary
        }
    
    async def _check_employee_task_consistency(self) -> Dict[str, Any]:
        """Check consistency between employees and tasks tables"""
        
        issues = []
        
        try:
            employees_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / "employees.csv"
            tasks_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / "tasks.csv"
            
            if employees_file.exists() and tasks_file.exists():
                employees_df = await self.csv_service.read_csv(employees_file)
                tasks_df = await self.csv_service.read_csv(tasks_file)
                
                # Check that all task assignees exist in employees table
                if "assignee" in tasks_df.columns and "employee_id" in employees_df.columns:
                    valid_employees = set(employees_df["employee_id"].dropna())
                    task_assignees = set(tasks_df["assignee"].dropna())
                    
                    invalid_assignees = task_assignees - valid_employees
                    if invalid_assignees:
                        issues.append(f"Tasks assigned to non-existent employees: {list(invalid_assignees)[:5]}")
        
        except Exception as e:
            issues.append(f"Failed to check employee-task consistency: {str(e)}")
        
        return {"issues": issues}
    
    async def _check_project_task_consistency(self) -> Dict[str, Any]:
        """Check consistency between projects and tasks tables"""
        
        issues = []
        
        try:
            projects_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / "projects.csv"
            tasks_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / "tasks.csv"
            
            if projects_file.exists() and tasks_file.exists():
                projects_df = await self.csv_service.read_csv(projects_file)
                tasks_df = await self.csv_service.read_csv(tasks_file)
                
                # Check that all task projects exist in projects table
                if "project_id" in tasks_df.columns and "project_id" in projects_df.columns:
                    valid_projects = set(projects_df["project_id"].dropna())
                    task_projects = set(tasks_df["project_id"].dropna())
                    
                    invalid_projects = task_projects - valid_projects
                    if invalid_projects:
                        issues.append(f"Tasks assigned to non-existent projects: {list(invalid_projects)[:5]}")
        
        except Exception as e:
            issues.append(f"Failed to check project-task consistency: {str(e)}")
        
        return {"issues": issues}
    
    async def _validate_expected_outcomes(self, 
                                        execution_results: List[ExecutionResult], 
                                        state: AgentState) -> Dict[str, Any]:
        """Validate that execution achieved expected outcomes"""
        
        errors = []
        warnings = []
        summary = {"expected_checks": 0, "outcomes_validated": 0}
        
        try:
            # Get resolution plan to compare against
            resolution_plan = state.get("resolution_plan", {})
            planned_steps = resolution_plan.get("steps", [])
            
            if not planned_steps:
                warnings.append("No planned steps available for outcome validation")
                return {"errors": errors, "warnings": warnings, "summary": summary}
            
            # Compare execution results against planned outcomes
            for planned_step in planned_steps:
                summary["expected_checks"] += 1
                step_id = planned_step["step_id"]
                expected_records = planned_step.get("estimated_records_affected", 0)
                
                # Find corresponding execution result
                execution_result = None
                for result in execution_results:
                    if result["step_id"] == step_id:
                        execution_result = result
                        break
                
                if not execution_result:
                    errors.append(f"Planned step {step_id} was not executed")
                    continue
                
                # Check records affected
                actual_records = execution_result.get("records_affected", 0)
                
                if expected_records > 0 and actual_records == 0:
                    errors.append(f"Step {step_id}: Expected {expected_records} records affected, got 0")
                elif abs(actual_records - expected_records) > max(expected_records * 0.5, 5):
                    # Allow 50% variance or 5 records, whichever is larger
                    warnings.append(
                        f"Step {step_id}: Record count variance - expected ~{expected_records}, "
                        f"got {actual_records}"
                    )
                
                if execution_result["success"]:
                    summary["outcomes_validated"] += 1
        
        except Exception as e:
            errors.append(f"Expected outcomes validation failed: {str(e)}")
        
        return {
            "errors": errors,
            "warnings": warnings,
            "summary": summary
        }
    
    def _validate_performance_metrics(self, execution_results: List[ExecutionResult]) -> Dict[str, Any]:
        """Validate performance metrics of execution"""
        
        warnings = []
        summary = {}
        
        try:
            execution_times = [r.get("execution_time", 0) for r in execution_results]
            records_affected = [r.get("records_affected", 0) for r in execution_results]
            
            # Calculate performance metrics
            total_time = sum(execution_times)
            total_records = sum(records_affected)
            avg_time_per_step = total_time / len(execution_results) if execution_results else 0
            
            summary["total_execution_time"] = total_time
            summary["total_records_affected"] = total_records
            summary["average_time_per_step"] = avg_time_per_step
            summary["steps_executed"] = len(execution_results)
            
            # Performance warnings
            if total_time > 600:  # 10 minutes
                warnings.append(f"Total execution time was high: {total_time:.1f} seconds")
            
            if avg_time_per_step > 60:  # 1 minute per step
                warnings.append(f"Average time per step was high: {avg_time_per_step:.1f} seconds")
            
            # Check for steps with no records affected (possible issues)
            zero_record_steps = [r["step_id"] for r in execution_results if r.get("records_affected", 0) == 0 and r["success"]]
            if zero_record_steps:
                warnings.append(f"Steps with no records affected: {zero_record_steps}")
            
            summary["performance_grade"] = self._calculate_performance_grade(total_time, len(execution_results))
        
        except Exception as e:
            warnings.append(f"Performance validation failed: {str(e)}")
        
        return {
            "warnings": warnings,
            "summary": summary
        }
    
    def _calculate_performance_grade(self, total_time: float, step_count: int) -> str:
        """Calculate performance grade based on execution metrics"""
        
        # Simple grading based on time per step
        avg_time = total_time / step_count if step_count > 0 else 0
        
        if avg_time < 5:
            return "Excellent"
        elif avg_time < 15:
            return "Good"
        elif avg_time < 60:
            return "Fair"
        else:
            return "Poor"
    
    def _involves_multiple_tables(self, execution_results: List[ExecutionResult]) -> bool:
        """Check if execution results involve multiple tables"""
        
        tables = set()
        for result in execution_results:
            changes_summary = result.get("changes_summary", {})
            table = changes_summary.get("table")
            if table:
                tables.add(table)
        
        return len(tables) > 1