"""
CSV Inspector Agent - Examines CSV files for data integrity and completeness
Analyzes file structure, validates schemas, and identifies data quality issues
"""

import asyncio
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import json
import re
import logging

from langsmith import traceable

from .base_agent import BaseAgent, track_performance, requires_state_fields
from ..core.state import AgentState, CSVInspectionResult
from ..services.csv_service import CSVService
from ..utils.validation_utils import ValidationUtils

logger = logging.getLogger(__name__)

class CSVInspectorAgent(BaseAgent):
    """Agent that inspects CSV files and analyzes their current state"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.csv_service = CSVService(config)
        self.validation_utils = ValidationUtils()
        
        # Configuration
        self.max_sample_rows = config.get("max_sample_rows", 10)
        self.data_quality_checks = config.get("enable_data_quality_checks", True)
    
    @traceable
    async def execute(self, state: AgentState) -> AgentState:
        """Execute CSV inspection for all relevant tables"""
        logger.info("CSV Inspector agent executing")
        
        # Validate required fields
        if not self.validate_state(state, ["jira_ticket", "csv_metadata", "business_rules"]):
            raise ValueError("Missing required state fields: ('jira_ticket', 'csv_metadata', 'business_rules')")
        
        try:
            # Determine which CSV files need inspection
            target_tables = self._determine_target_tables(
                state["jira_ticket"],
                state.get("resolution_plan", {})
            )
            
            # Inspect each target CSV file
            inspection_results = {}
            for table_name in target_tables:
                logger.info(f"Inspecting CSV file: {table_name}")
                
                result = await self._inspect_csv_file(
                    table_name=table_name,
                    metadata=state["csv_metadata"].get(table_name, {}),
                    business_rules=state["business_rules"],
                    ticket_context=state["jira_ticket"]
                )
                
                inspection_results[table_name] = result
            
            # Perform cross-table analysis
            cross_table_analysis = await self._analyze_cross_table_relationships(
                inspection_results,
                state["business_rules"]
            )
            
            # Update state
            state["csv_inspection_results"] = inspection_results
            state["cross_table_analysis"] = cross_table_analysis
            
            # Generate data quality assessment
            state["data_quality_assessment"] = self._assess_overall_data_quality(
                inspection_results,
                cross_table_analysis
            )
            
            logger.info(f"CSV inspection completed for {len(target_tables)} tables")
            return state
            
        except Exception as e:
            logger.error(f"CSV inspection failed: {str(e)}")
            return self.handle_error(state, e, "csv_inspection")
    
    def _determine_target_tables(self, 
                               jira_ticket: Dict[str, Any],
                               resolution_plan: Dict[str, Any]) -> List[str]:
        """Determine which CSV tables need inspection"""
        
        target_tables = set()
        
        # From Jira ticket
        affected_tables = jira_ticket.get("affected_tables", "")
        if affected_tables:
            if isinstance(affected_tables, str):
                target_tables.update([t.strip() for t in affected_tables.split(",")])
            elif isinstance(affected_tables, list):
                target_tables.update(affected_tables)
        
        # From resolution plan
        if resolution_plan and "steps" in resolution_plan:
            for step in resolution_plan["steps"]:
                if "target_table" in step:
                    target_tables.add(step["target_table"])
        
        # Default tables if none specified
        if not target_tables:
            target_tables = {"employees", "projects", "tasks"}
        
        # Filter to existing tables
        existing_tables = []
        for table in target_tables:
            csv_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{table}.csv"
            if csv_file.exists():
                existing_tables.append(table)
            else:
                logger.warning(f"CSV file not found: {csv_file}")
        
        return existing_tables
    
    @traceable
    @track_performance("inspect_csv_file")
    async def _inspect_csv_file(self,
                              table_name: str,
                              metadata: Dict[str, Any],
                              business_rules: Dict[str, Any],
                              ticket_context: Dict[str, Any]) -> CSVInspectionResult:
        """Perform comprehensive inspection of a single CSV file"""
        
        csv_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{table_name}.csv"
        
        # Initialize result structure
        result = CSVInspectionResult(
            file_name=table_name,
            exists=csv_file.exists(),
            record_count=0,
            schema_valid=False,
            missing_columns=[],
            data_quality_issues=[],
            business_rule_violations=[],
            sample_data={},
            relevant_records=[]
        )
        
        if not csv_file.exists():
            result["data_quality_issues"].append(f"CSV file {csv_file} does not exist")
            return result
        
        try:
            # Load CSV file
            df = await self.csv_service.read_csv(csv_file)
            result["record_count"] = len(df)
            
            # Schema validation
            schema_validation = self._validate_schema(df, metadata)
            result["schema_valid"] = schema_validation["is_valid"]
            result["missing_columns"] = schema_validation["missing_columns"]
            
            # Data quality checks
            if self.data_quality_checks:
                data_quality_issues = await self._check_data_quality(df, metadata, table_name)
                result["data_quality_issues"].extend(data_quality_issues)
            
            # Business rule validation
            business_violations = self._check_business_rules(df, business_rules, table_name)
            result["business_rule_violations"] = business_violations
            
            # Sample data
            result["sample_data"] = self._get_sample_data(df)
            
            # Find records relevant to the ticket
            result["relevant_records"] = await self._find_relevant_records(
                df, ticket_context, table_name
            )
            
            logger.info(f"Inspected {table_name}: {len(df)} records, {len(result['data_quality_issues'])} issues")
            
        except Exception as e:
            logger.error(f"Failed to inspect {table_name}: {str(e)}")
            result["data_quality_issues"].append(f"Failed to read/analyze file: {str(e)}")
        
        return result
    
    def _validate_schema(self, df: pd.DataFrame, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Validate DataFrame schema against metadata"""
        
        if not metadata or "columns" not in metadata:
            return {"is_valid": True, "missing_columns": [], "extra_columns": []}
        
        expected_columns = set(metadata["columns"].keys())
        actual_columns = set(df.columns)
        
        missing_columns = list(expected_columns - actual_columns)
        extra_columns = list(actual_columns - expected_columns)
        
        # Check data types
        type_mismatches = []
        for col_name, col_def in metadata["columns"].items():
            if col_name in df.columns:
                expected_type = col_def.get("type", "string")
                
                # Basic type checking
                if expected_type == "integer" and not pd.api.types.is_integer_dtype(df[col_name]):
                    # Check if values can be converted to int
                    try:
                        pd.to_numeric(df[col_name].dropna(), downcast='integer')
                    except (ValueError, TypeError):
                        type_mismatches.append(f"{col_name}: expected integer")
                
                elif expected_type == "date":
                    # Check if values look like dates
                    sample_values = df[col_name].dropna().head(5)
                    date_pattern = r'\d{4}-\d{2}-\d{2}'
                    if not all(re.match(date_pattern, str(val)) for val in sample_values):
                        type_mismatches.append(f"{col_name}: expected date format YYYY-MM-DD")
        
        is_valid = len(missing_columns) == 0 and len(type_mismatches) == 0
        
        return {
            "is_valid": is_valid,
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
            "type_mismatches": type_mismatches
        }
    
    async def _check_data_quality(self, 
                                df: pd.DataFrame, 
                                metadata: Dict[str, Any],
                                table_name: str) -> List[str]:
        """Perform comprehensive data quality checks"""
        
        issues = []
        
        # Check for completely empty DataFrame
        if df.empty:
            issues.append("Table is completely empty")
            return issues
        
        # Column-specific checks
        if metadata and "columns" in metadata:
            for col_name, col_def in metadata["columns"].items():
                if col_name not in df.columns:
                    continue
                
                col_series = df[col_name]
                
                # Required field checks
                if col_def.get("required", False):
                    null_count = col_series.isnull().sum()
                    if null_count > 0:
                        issues.append(f"{col_name}: {null_count} null values in required field")
                
                # Pattern validation
                if "pattern" in col_def:
                    pattern = col_def["pattern"]
                    non_null_values = col_series.dropna()
                    if len(non_null_values) > 0:
                        invalid_pattern = ~non_null_values.astype(str).str.match(pattern, na=False)
                        invalid_count = invalid_pattern.sum()
                        if invalid_count > 0:
                            issues.append(f"{col_name}: {invalid_count} values don't match pattern {pattern}")
                
                # Enum validation
                if "enum" in col_def:
                    valid_values = set(col_def["enum"])
                    invalid_values = set(col_series.dropna()) - valid_values
                    if invalid_values:
                        issues.append(f"{col_name}: invalid values found: {list(invalid_values)[:5]}")
                
                # Range validation
                if col_def.get("type") in ["integer", "float"]:
                    numeric_series = pd.to_numeric(col_series, errors='coerce').dropna()
                    
                    if "min_value" in col_def:
                        min_violations = (numeric_series < col_def["min_value"]).sum()
                        if min_violations > 0:
                            issues.append(f"{col_name}: {min_violations} values below minimum {col_def['min_value']}")
                    
                    if "max_value" in col_def:
                        max_violations = (numeric_series > col_def["max_value"]).sum()
                        if max_violations > 0:
                            issues.append(f"{col_name}: {max_violations} values above maximum {col_def['max_value']}")
        
        # General data quality checks
        
        # Check for duplicate primary keys
        if metadata and "primary_key" in metadata:
            pk_col = metadata["primary_key"]
            if pk_col in df.columns:
                duplicate_count = df[pk_col].duplicated().sum()
                if duplicate_count > 0:
                    issues.append(f"Primary key {pk_col}: {duplicate_count} duplicate values")
        
        # Check for extremely high null percentages
        for col in df.columns:
            null_percentage = (df[col].isnull().sum() / len(df)) * 100
            if null_percentage > 90:
                issues.append(f"{col}: {null_percentage:.1f}% null values (extremely high)")
        
        # Check for suspiciously uniform data
        for col in df.select_dtypes(include=['object']).columns:
            unique_count = df[col].nunique()
            if unique_count == 1 and len(df) > 1:
                issues.append(f"{col}: all values are identical (suspicious)")
        
        # Check for reasonable record count
        if len(df) == 0:
            issues.append("Table has no records")
        elif len(df) > 100000:
            issues.append(f"Table has {len(df)} records (very large, may impact performance)")
        
        return issues
    
    def _check_business_rules(self,
                            df: pd.DataFrame,
                            business_rules: Dict[str, Any],
                            table_name: str) -> List[str]:
        """Check business rule violations"""
        
        violations = []
        
        if not business_rules:
            return violations
        
        # Check data quality rules
        dq_rules = business_rules.get("data_quality_rules", [])
        for rule in dq_rules:
            if rule.get("table") == table_name:
                rule_type = rule.get("rule_type")
                
                if rule_type == "unique" and "column" in rule:
                    col = rule["column"]
                    if col in df.columns:
                        duplicate_count = df[col].duplicated().sum()
                        if duplicate_count > 0:
                            violations.append(f"Rule {rule.get('rule_id', 'unknown')}: {duplicate_count} duplicate values in {col}")
                
                elif rule_type == "date_range" and "condition" in rule:
                    # Parse condition like "end_date > start_date"
                    condition = rule["condition"]
                    try:
                        # Simple parsing for date range conditions
                        if ">" in condition:
                            left, right = condition.split(">")
                            left, right = left.strip(), right.strip()
                            if left in df.columns and right in df.columns:
                                left_dates = pd.to_datetime(df[left], errors='coerce')
                                right_dates = pd.to_datetime(df[right], errors='coerce')
                                violations_mask = (left_dates <= right_dates) & left_dates.notna() & right_dates.notna()
                                violation_count = violations_mask.sum()
                                if violation_count > 0:
                                    violations.append(f"Rule {rule.get('rule_id', 'unknown')}: {violation_count} date range violations")
                    except Exception as e:
                        logger.warning(f"Failed to check rule {rule.get('rule_id')}: {str(e)}")
        
        return violations
    
    def _get_sample_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get sample data for inspection"""
        
        if df.empty:
            return {"message": "No data available"}
        
        # Get sample rows
        sample_size = min(self.max_sample_rows, len(df))
        sample_df = df.head(sample_size)
        
        # Convert to dict, handling various data types
        sample_data = {
            "total_records": len(df),
            "sample_size": sample_size,
            "columns": list(df.columns),
            "sample_records": []
        }
        
        for _, row in sample_df.iterrows():
            record = {}
            for col, value in row.items():
                # Convert various types to JSON-serializable formats
                if pd.isna(value):
                    record[col] = None
                elif isinstance(value, pd.Timestamp) or pd.isna(value):
                    record[col] = str(value) if not pd.isna(value) else None
                else:
                    record[col] = str(value) if not isinstance(value, (int, float, bool)) else value
            
            sample_data["sample_records"].append(record)
        
        return sample_data
    
    async def _find_relevant_records(self,
                                   df: pd.DataFrame,
                                   ticket_context: Dict[str, Any],
                                   table_name: str) -> List[Dict[str, Any]]:
        """Find records relevant to the Jira ticket context"""
        
        if df.empty:
            return []
        
        relevant_records = []
        
        try:
            # Extract search terms from ticket
            search_terms = self._extract_search_terms(ticket_context)
            
            if not search_terms:
                return []
            
            # Search across text columns
            text_columns = df.select_dtypes(include=['object']).columns
            
            for _, row in df.iterrows():
                relevance_score = 0
                matches = []
                
                # Check each text column for search terms
                for col in text_columns:
                    cell_value = str(row[col]).lower()
                    
                    for term in search_terms:
                        if term.lower() in cell_value:
                            relevance_score += 1
                            matches.append(f"{col}: {term}")
                
                # Include records with high relevance
                if relevance_score > 0:
                    record = row.to_dict()
                    
                    # Convert non-serializable types
                    for key, value in record.items():
                        if pd.isna(value):
                            record[key] = None
                        elif isinstance(value, pd.Timestamp) or pd.isna(value):
                            record[key] = str(value) if not pd.isna(value) else None
                        elif not isinstance(value, (int, float, bool, str, type(None))):
                            record[key] = str(value)
                    
                    relevant_records.append({
                        "record": record,
                        "relevance_score": relevance_score,
                        "matches": matches
                    })
            
            # Sort by relevance and limit results
            relevant_records.sort(key=lambda x: x["relevance_score"], reverse=True)
            return relevant_records[:20]  # Limit to top 20
            
        except Exception as e:
            logger.warning(f"Failed to find relevant records in {table_name}: {str(e)}")
            return []
    
    def _extract_search_terms(self, ticket_context: Dict[str, Any]) -> List[str]:
        """Extract search terms from ticket context"""
        
        search_terms = []
        
        # Extract from summary and description
        for field in ["summary", "description"]:
            text = ticket_context.get(field, "")
            if text:
                # Extract quoted strings
                quoted_matches = re.findall(r'"([^"]*)"', text)
                search_terms.extend(quoted_matches)
                
                # Extract specific patterns (IDs, names, etc.)
                id_patterns = [
                    r'EMP\d{4}',  # Employee IDs
                    r'PROJ\d{3}', # Project IDs  
                    r'TASK\d{4}', # Task IDs
                ]
                
                for pattern in id_patterns:
                    matches = re.findall(pattern, text)
                    search_terms.extend(matches)
                
                # Extract potential names and emails
                name_matches = re.findall(r'([A-Z][a-z]+ [A-Z][a-z]+)', text)  # "John Doe"
                search_terms.extend(name_matches)
                
                email_matches = re.findall(r'([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})', text)
                search_terms.extend(email_matches)
        
        # Remove duplicates and empty terms
        search_terms = list(set([term.strip() for term in search_terms if term.strip()]))
        
        logger.debug(f"Extracted search terms: {search_terms}")
        return search_terms
    
    async def _analyze_cross_table_relationships(self,
                                               inspection_results: Dict[str, CSVInspectionResult],
                                               business_rules: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze relationships and consistency across tables"""
        
        cross_analysis = {
            "referential_integrity_issues": [],
            "consistency_issues": [],
            "relationship_analysis": {}
        }
        
        try:
            # Load all inspected tables
            table_data = {}
            for table_name, result in inspection_results.items():
                if result["exists"] and result["record_count"] > 0:
                    csv_file = Path(self.config.get("csv_files_dir", "./data/csv_files")) / f"{table_name}.csv"
                    try:
                        df = await self.csv_service.read_csv(csv_file)
                        table_data[table_name] = df
                    except Exception as e:
                        logger.warning(f"Failed to load {table_name} for cross-analysis: {str(e)}")
            
            # Check cross-table rules
            cross_table_rules = business_rules.get("cross_table_rules", [])
            for rule in cross_table_rules:
                try:
                    tables = rule.get("tables", [])
                    condition = rule.get("condition", "")
                    
                    if len(tables) >= 2 and condition:
                        issues = self._check_cross_table_rule(table_data, tables, condition, rule)
                        if issues:
                            cross_analysis["referential_integrity_issues"].extend(issues)
                            
                except Exception as e:
                    logger.warning(f"Failed to check cross-table rule {rule.get('rule_id')}: {str(e)}")
            
            # Analyze relationships
            cross_analysis["relationship_analysis"] = self._analyze_relationships(table_data)
            
        except Exception as e:
            logger.error(f"Cross-table analysis failed: {str(e)}")
            cross_analysis["analysis_error"] = str(e)
        
        return cross_analysis
    
    def _check_cross_table_rule(self,
                               table_data: Dict[str, pd.DataFrame],
                               tables: List[str],
                               condition: str,
                               rule: Dict[str, Any]) -> List[str]:
        """Check a specific cross-table business rule"""
        
        issues = []
        
        try:
            # Simple foreign key checking
            if "IN" in condition:
                # Parse condition like "projects.project_manager IN employees.employee_id"
                parts = condition.split(" IN ")
                if len(parts) == 2:
                    left_part = parts[0].strip()
                    right_part = parts[1].strip()
                    
                    # Parse table.column format
                    left_table, left_col = left_part.split(".")
                    right_table, right_col = right_part.split(".")
                    
                    if (left_table in table_data and right_table in table_data and
                        left_col in table_data[left_table].columns and 
                        right_col in table_data[right_table].columns):
                        
                        # Check referential integrity
                        left_values = set(table_data[left_table][left_col].dropna())
                        right_values = set(table_data[right_table][right_col].dropna())
                        
                        missing_refs = left_values - right_values
                        if missing_refs:
                            issues.append(
                                f"Rule {rule.get('rule_id', 'unknown')}: "
                                f"{len(missing_refs)} invalid references from {left_table}.{left_col} "
                                f"to {right_table}.{right_col}"
                            )
            
        except Exception as e:
            logger.warning(f"Failed to check rule condition '{condition}': {str(e)}")
        
        return issues
    
    def _analyze_relationships(self, table_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
        """Analyze relationships between tables"""
        
        relationships = {}
        
        # Look for common column patterns that suggest relationships
        common_id_patterns = {
            "employee_id": "employees",
            "project_id": "projects", 
            "task_id": "tasks",
            "manager_id": "employees"
        }
        
        for table_name, df in table_data.items():
            table_relationships = []
            
            for col in df.columns:
                col_lower = col.lower()
                
                # Check if column suggests relationship to another table
                for pattern, target_table in common_id_patterns.items():
                    if pattern in col_lower and target_table in table_data and target_table != table_name:
                        # Analyze the relationship
                        source_values = set(df[col].dropna())
                        target_pk_col = self._guess_primary_key(target_table, table_data[target_table])
                        
                        if target_pk_col:
                            target_values = set(table_data[target_table][target_pk_col].dropna())
                            
                            # Calculate relationship metrics
                            valid_refs = len(source_values & target_values)
                            invalid_refs = len(source_values - target_values)
                            
                            relationship = {
                                "source_column": col,
                                "target_table": target_table,
                                "target_column": target_pk_col,
                                "total_references": len(source_values),
                                "valid_references": valid_refs,
                                "invalid_references": invalid_refs,
                                "integrity_percentage": (valid_refs / len(source_values) * 100) if source_values else 0
                            }
                            
                            table_relationships.append(relationship)
            
            if table_relationships:
                relationships[table_name] = table_relationships
        
        return relationships
    
    def _guess_primary_key(self, table_name: str, df: pd.DataFrame) -> Optional[str]:
        """Guess the primary key column for a table"""
        
        # Common primary key patterns
        pk_patterns = [
            f"{table_name[:-1]}_id",  # employees -> employee_id
            f"{table_name}_id",       # employees -> employees_id
            "id",
            f"{table_name[:-1]}id",   # employees -> employeeid
        ]
        
        for pattern in pk_patterns:
            if pattern in df.columns:
                return pattern
        
        # Look for columns with "id" in name
        id_columns = [col for col in df.columns if "id" in col.lower()]
        if id_columns:
            return id_columns[0]
        
        return None
    
    def _assess_overall_data_quality(self,
                                   inspection_results: Dict[str, CSVInspectionResult],
                                   cross_table_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Assess overall data quality across all tables"""
        
        assessment = {
            "overall_score": 0.0,
            "table_scores": {},
            "critical_issues": [],
            "warnings": [],
            "recommendations": []
        }
        
        table_scores = []
        
        for table_name, result in inspection_results.items():
            if not result["exists"]:
                assessment["critical_issues"].append(f"Table {table_name} does not exist")
                table_scores.append(0.0)
                continue
            
            # Calculate table score
            score = 100.0
            
            # Schema issues
            if not result["schema_valid"]:
                score -= 20.0
                assessment["warnings"].append(f"{table_name}: Schema validation failed")
            
            # Data quality issues
            dq_issues = len(result["data_quality_issues"])
            if dq_issues > 0:
                penalty = min(dq_issues * 5, 30)  # Max 30 points penalty
                score -= penalty
                if dq_issues > 5:
                    assessment["critical_issues"].append(f"{table_name}: {dq_issues} data quality issues")
                else:
                    assessment["warnings"].append(f"{table_name}: {dq_issues} data quality issues")
            
            # Business rule violations
            br_violations = len(result["business_rule_violations"])
            if br_violations > 0:
                penalty = min(br_violations * 10, 40)  # Max 40 points penalty
                score -= penalty
                assessment["critical_issues"].append(f"{table_name}: {br_violations} business rule violations")
            
            # Empty table penalty
            if result["record_count"] == 0:
                score = 0.0
                assessment["critical_issues"].append(f"{table_name}: Table is empty")
            
            table_scores.append(max(0.0, score))
            assessment["table_scores"][table_name] = max(0.0, score)
        
        # Overall score is average of table scores
        assessment["overall_score"] = sum(table_scores) / len(table_scores) if table_scores else 0.0
        
        # Cross-table issues
        ref_issues = len(cross_table_analysis.get("referential_integrity_issues", []))
        if ref_issues > 0:
            assessment["overall_score"] -= min(ref_issues * 5, 20)
            assessment["critical_issues"].extend(cross_table_analysis["referential_integrity_issues"])
        
        # Generate recommendations
        if assessment["overall_score"] < 70:
            assessment["recommendations"].append("Significant data quality issues detected - manual review recommended")
        
        if ref_issues > 0:
            assessment["recommendations"].append("Fix referential integrity issues before making changes")
        
        if any(not result["exists"] for result in inspection_results.values()):
            assessment["recommendations"].append("Create missing CSV files before proceeding")
        
        return assessment