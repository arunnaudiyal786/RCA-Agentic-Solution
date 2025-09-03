"""
Validation utilities for data quality and business rule checking
"""

import pandas as pd
import re
from typing import Dict, Any, List, Optional, Tuple
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class ValidationUtils:
    """Utility class for data validation and quality checks"""
    
    def __init__(self):
        self.validation_cache = {}
    
    def validate_data_types(self, df: pd.DataFrame, column_definitions: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate data types against column definitions"""
        
        validation_results = []
        
        for column_name, column_def in column_definitions.items():
            if column_name not in df.columns:
                validation_results.append({
                    "column": column_name,
                    "type": "missing_column",
                    "severity": "error",
                    "message": f"Column '{column_name}' is missing from the data"
                })
                continue
            
            expected_type = column_def.get("type", "string")
            column_data = df[column_name]
            
            # Skip validation for completely null columns
            if column_data.isnull().all():
                if column_def.get("required", False):
                    validation_results.append({
                        "column": column_name,
                        "type": "required_field_empty",
                        "severity": "error", 
                        "message": f"Required column '{column_name}' has no values"
                    })
                continue
            
            # Type-specific validation
            if expected_type == "integer":
                issues = self._validate_integer_column(column_data, column_name, column_def)
                validation_results.extend(issues)
            
            elif expected_type == "float":
                issues = self._validate_float_column(column_data, column_name, column_def)
                validation_results.extend(issues)
            
            elif expected_type == "date":
                issues = self._validate_date_column(column_data, column_name, column_def)
                validation_results.extend(issues)
            
            elif expected_type == "string":
                issues = self._validate_string_column(column_data, column_name, column_def)
                validation_results.extend(issues)
        
        return validation_results
    
    def _validate_integer_column(self, series: pd.Series, column_name: str, column_def: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Validate integer column"""
        issues = []
        
        # Convert to numeric and check for conversion errors
        numeric_series = pd.to_numeric(series, errors='coerce')
        conversion_errors = series.notnull() & numeric_series.isnull()
        
        if conversion_errors.any():
            error_count = conversion_errors.sum()
            issues.append({
                "column": column_name,
                "type": "type_conversion_error",
                "severity": "error",
                "message": f"{error_count} values cannot be converted to integer",
                "details": {"error_count": int(error_count)}
            })
        
        # Check integer constraints
        valid_numbers = numeric_series.dropna()
        if len(valid_numbers) > 0:
            # Check if values are actually integers (not floats)
            non_integer_mask = valid_numbers != valid_numbers.astype(int)
            if non_integer_mask.any():
                issues.append({
                    "column": column_name,
                    "type": "non_integer_values",
                    "severity": "warning",
                    "message": f"{non_integer_mask.sum()} values are not integers",
                    "details": {"non_integer_count": int(non_integer_mask.sum())}
                })
            
            # Range validation
            if "min_value" in column_def:
                min_violations = (valid_numbers < column_def["min_value"]).sum()
                if min_violations > 0:
                    issues.append({
                        "column": column_name,
                        "type": "min_value_violation",
                        "severity": "error",
                        "message": f"{min_violations} values below minimum {column_def['min_value']}",
                        "details": {"violation_count": int(min_violations), "min_value": column_def["min_value"]}
                    })
            
            if "max_value" in column_def:
                max_violations = (valid_numbers > column_def["max_value"]).sum()
                if max_violations > 0:
                    issues.append({
                        "column": column_name,
                        "type": "max_value_violation", 
                        "severity": "error",
                        "message": f"{max_violations} values above maximum {column_def['max_value']}",
                        "details": {"violation_count": int(max_violations), "max_value": column_def["max_value"]}
                    })
        
        return issues
    
    def _validate_float_column(self, series: pd.Series, column_name: str, column_def: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Validate float column"""
        issues = []
        
        # Convert to numeric
        numeric_series = pd.to_numeric(series, errors='coerce')
        conversion_errors = series.notnull() & numeric_series.isnull()
        
        if conversion_errors.any():
            issues.append({
                "column": column_name,
                "type": "type_conversion_error",
                "severity": "error",
                "message": f"{conversion_errors.sum()} values cannot be converted to float",
                "details": {"error_count": int(conversion_errors.sum())}
            })
        
        # Range validation for valid numbers
        valid_numbers = numeric_series.dropna()
        if len(valid_numbers) > 0:
            if "min_value" in column_def:
                min_violations = (valid_numbers < column_def["min_value"]).sum()
                if min_violations > 0:
                    issues.append({
                        "column": column_name,
                        "type": "min_value_violation",
                        "severity": "error", 
                        "message": f"{min_violations} values below minimum {column_def['min_value']}",
                        "details": {"violation_count": int(min_violations)}
                    })
            
            if "max_value" in column_def:
                max_violations = (valid_numbers > column_def["max_value"]).sum()
                if max_violations > 0:
                    issues.append({
                        "column": column_name,
                        "type": "max_value_violation",
                        "severity": "error",
                        "message": f"{max_violations} values above maximum {column_def['max_value']}",
                        "details": {"violation_count": int(max_violations)}
                    })
        
        return issues
    
    def _validate_date_column(self, series: pd.Series, column_name: str, column_def: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Validate date column"""
        issues = []
        
        date_format = column_def.get("format", "YYYY-MM-DD")
        
        # Try to parse dates
        date_series = pd.to_datetime(series, errors='coerce', format=None)
        conversion_errors = series.notnull() & date_series.isnull()
        
        if conversion_errors.any():
            issues.append({
                "column": column_name,
                "type": "date_parse_error",
                "severity": "error",
                "message": f"{conversion_errors.sum()} values cannot be parsed as dates",
                "details": {"error_count": int(conversion_errors.sum()), "expected_format": date_format}
            })
        
        # Check date format consistency (if specific format expected)
        if date_format == "YYYY-MM-DD":
            valid_dates = series.dropna()
            date_pattern = r'^\d{4}-\d{2}-\d{2}$'
            
            format_violations = ~valid_dates.astype(str).str.match(date_pattern)
            if format_violations.any():
                issues.append({
                    "column": column_name,
                    "type": "date_format_violation",
                    "severity": "warning",
                    "message": f"{format_violations.sum()} dates don't match expected format {date_format}",
                    "details": {"violation_count": int(format_violations.sum())}
                })
        
        return issues
    
    def _validate_string_column(self, series: pd.Series, column_name: str, column_def: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Validate string column"""
        issues = []
        
        # Length validation
        if "max_length" in column_def:
            max_length = column_def["max_length"]
            string_series = series.astype(str)
            length_violations = (string_series.str.len() > max_length)
            
            if length_violations.any():
                issues.append({
                    "column": column_name,
                    "type": "max_length_violation",
                    "severity": "warning",
                    "message": f"{length_violations.sum()} values exceed maximum length {max_length}",
                    "details": {"violation_count": int(length_violations.sum()), "max_length": max_length}
                })
        
        # Pattern validation
        if "pattern" in column_def:
            pattern = column_def["pattern"]
            try:
                non_null_values = series.dropna().astype(str)
                pattern_violations = ~non_null_values.str.match(pattern)
                
                if pattern_violations.any():
                    issues.append({
                        "column": column_name,
                        "type": "pattern_violation",
                        "severity": "error",
                        "message": f"{pattern_violations.sum()} values don't match required pattern",
                        "details": {"violation_count": int(pattern_violations.sum()), "pattern": pattern}
                    })
            except re.error as e:
                issues.append({
                    "column": column_name,
                    "type": "invalid_pattern",
                    "severity": "error",
                    "message": f"Invalid regex pattern: {str(e)}",
                    "details": {"pattern": pattern}
                })
        
        # Enum validation
        if "enum" in column_def:
            valid_values = set(column_def["enum"])
            non_null_values = series.dropna()
            invalid_values = set(non_null_values) - valid_values
            
            if invalid_values:
                issues.append({
                    "column": column_name,
                    "type": "enum_violation",
                    "severity": "error",
                    "message": f"Found {len(invalid_values)} invalid enum values",
                    "details": {
                        "invalid_values": list(invalid_values)[:10],  # Limit to 10 examples
                        "valid_values": list(valid_values)
                    }
                })
        
        return issues
    
    def validate_required_fields(self, df: pd.DataFrame, column_definitions: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate that required fields have values"""
        issues = []
        
        for column_name, column_def in column_definitions.items():
            if column_def.get("required", False):
                if column_name not in df.columns:
                    issues.append({
                        "column": column_name,
                        "type": "missing_required_column",
                        "severity": "error",
                        "message": f"Required column '{column_name}' is missing"
                    })
                else:
                    null_count = df[column_name].isnull().sum()
                    if null_count > 0:
                        issues.append({
                            "column": column_name,
                            "type": "required_field_nulls",
                            "severity": "error",
                            "message": f"Required column '{column_name}' has {null_count} null values",
                            "details": {"null_count": int(null_count)}
                        })
        
        return issues
    
    def validate_uniqueness(self, df: pd.DataFrame, unique_columns: List[str]) -> List[Dict[str, Any]]:
        """Validate uniqueness constraints"""
        issues = []
        
        for column_name in unique_columns:
            if column_name not in df.columns:
                issues.append({
                    "column": column_name,
                    "type": "missing_unique_column",
                    "severity": "error",
                    "message": f"Unique constraint column '{column_name}' is missing"
                })
                continue
            
            # Check for duplicates
            duplicate_mask = df[column_name].duplicated(keep=False)
            duplicate_count = duplicate_mask.sum()
            
            if duplicate_count > 0:
                unique_duplicates = df[column_name][duplicate_mask].nunique()
                issues.append({
                    "column": column_name,
                    "type": "uniqueness_violation",
                    "severity": "error",
                    "message": f"Found {duplicate_count} duplicate values ({unique_duplicates} unique duplicated values)",
                    "details": {
                        "total_duplicates": int(duplicate_count),
                        "unique_duplicated_values": int(unique_duplicates)
                    }
                })
        
        return issues
    
    def validate_referential_integrity(self, 
                                     source_df: pd.DataFrame,
                                     source_column: str,
                                     target_df: pd.DataFrame, 
                                     target_column: str) -> List[Dict[str, Any]]:
        """Validate referential integrity between tables"""
        issues = []
        
        if source_column not in source_df.columns:
            issues.append({
                "type": "missing_source_column",
                "severity": "error",
                "message": f"Source column '{source_column}' not found",
                "details": {"source_column": source_column}
            })
            return issues
        
        if target_column not in target_df.columns:
            issues.append({
                "type": "missing_target_column",
                "severity": "error",
                "message": f"Target column '{target_column}' not found",
                "details": {"target_column": target_column}
            })
            return issues
        
        # Get non-null values from source
        source_values = set(source_df[source_column].dropna())
        target_values = set(target_df[target_column].dropna())
        
        # Find orphaned references
        orphaned_values = source_values - target_values
        
        if orphaned_values:
            issues.append({
                "type": "referential_integrity_violation",
                "severity": "error",
                "message": f"Found {len(orphaned_values)} orphaned references",
                "details": {
                    "source_column": source_column,
                    "target_column": target_column,
                    "orphaned_count": len(orphaned_values),
                    "orphaned_values": list(orphaned_values)[:10]  # Limit examples
                }
            })
        
        return issues
    
    def calculate_data_quality_score(self, validation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate overall data quality score based on validation results"""
        
        if not validation_results:
            return {
                "overall_score": 100.0,
                "error_count": 0,
                "warning_count": 0,
                "critical_issues": []
            }
        
        error_count = sum(1 for result in validation_results if result.get("severity") == "error")
        warning_count = sum(1 for result in validation_results if result.get("severity") == "warning")
        
        # Calculate score (start with 100, deduct points for issues)
        score = 100.0
        score -= error_count * 10  # 10 points per error
        score -= warning_count * 2  # 2 points per warning
        
        # Ensure score doesn't go below 0
        score = max(0.0, score)
        
        # Identify critical issues
        critical_issues = []
        critical_types = ["missing_required_column", "uniqueness_violation", "referential_integrity_violation"]
        
        for result in validation_results:
            if result.get("type") in critical_types:
                critical_issues.append(result["message"])
        
        return {
            "overall_score": score,
            "error_count": error_count,
            "warning_count": warning_count,
            "total_issues": len(validation_results),
            "critical_issues": critical_issues,
            "grade": self._get_quality_grade(score)
        }
    
    def _get_quality_grade(self, score: float) -> str:
        """Get quality grade based on score"""
        if score >= 95:
            return "A+"
        elif score >= 90:
            return "A"
        elif score >= 85:
            return "B+"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        else:
            return "F"