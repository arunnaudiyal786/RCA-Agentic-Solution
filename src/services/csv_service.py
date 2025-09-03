"""
CSV Service for file operations and data management
Handles CSV reading, writing, validation, and backup operations
"""

import asyncio
import pandas as pd
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Union
import logging
import json

logger = logging.getLogger(__name__)

class CSVService:
    """Service for CSV file operations with backup and validation"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.csv_files_dir = Path(config.get("csv_files_dir", "./data/csv_files"))
        self.backups_dir = Path(config.get("backups_dir", "./data/backups"))
        
        # Ensure directories exist
        self.csv_files_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
    
    async def read_csv(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Read CSV file asynchronously"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        
        try:
            # Run pandas read_csv in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            df = await loop.run_in_executor(
                None,
                lambda: pd.read_csv(file_path, encoding='utf-8')
            )
            
            logger.debug(f"Read CSV file: {file_path} ({len(df)} rows)")
            return df
            
        except Exception as e:
            logger.error(f"Failed to read CSV file {file_path}: {str(e)}")
            raise
    
    async def write_csv(self, 
                       df: pd.DataFrame, 
                       file_path: Union[str, Path],
                       backup: bool = True) -> bool:
        """Write DataFrame to CSV file with optional backup"""
        file_path = Path(file_path)
        
        try:
            # Create backup if requested and file exists
            backup_path = None
            if backup and file_path.exists():
                backup_path = await self.create_backup(file_path)
                logger.info(f"Created backup: {backup_path}")
            
            # Write CSV in thread pool
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: df.to_csv(file_path, index=False, encoding='utf-8')
            )
            
            logger.info(f"Wrote CSV file: {file_path} ({len(df)} rows)")
            return True
            
        except Exception as e:
            logger.error(f"Failed to write CSV file {file_path}: {str(e)}")
            
            # Restore from backup if write failed
            if backup_path and backup_path.exists():
                logger.info(f"Restoring from backup: {backup_path}")
                shutil.copy2(backup_path, file_path)
            
            raise
    
    async def create_backup(self, file_path: Union[str, Path]) -> Path:
        """Create backup of CSV file"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File to backup does not exist: {file_path}")
        
        # Generate backup filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_name = f"{file_path.stem}_{timestamp}.csv"
        backup_path = self.backups_dir / backup_name
        
        try:
            # Copy file
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: shutil.copy2(file_path, backup_path)
            )
            
            logger.debug(f"Created backup: {file_path} -> {backup_path}")
            return backup_path
            
        except Exception as e:
            logger.error(f"Failed to create backup: {str(e)}")
            raise
    
    async def restore_from_backup(self, backup_path: Union[str, Path], target_path: Union[str, Path]) -> bool:
        """Restore CSV file from backup"""
        backup_path = Path(backup_path)
        target_path = Path(target_path)
        
        if not backup_path.exists():
            logger.error(f"Backup file does not exist: {backup_path}")
            return False
        
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: shutil.copy2(backup_path, target_path)
            )
            
            logger.info(f"Restored from backup: {backup_path} -> {target_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to restore from backup: {str(e)}")
            return False
    
    def get_csv_files(self) -> List[Path]:
        """Get list of all CSV files"""
        try:
            return list(self.csv_files_dir.glob("*.csv"))
        except Exception as e:
            logger.error(f"Failed to list CSV files: {str(e)}")
            return []
    
    async def validate_csv_structure(self, file_path: Union[str, Path], expected_columns: List[str]) -> Dict[str, Any]:
        """Validate CSV file structure"""
        file_path = Path(file_path)
        
        result = {
            "is_valid": False,
            "missing_columns": [],
            "extra_columns": [],
            "row_count": 0,
            "error": None
        }
        
        try:
            df = await self.read_csv(file_path)
            
            actual_columns = set(df.columns)
            expected_columns_set = set(expected_columns)
            
            result["missing_columns"] = list(expected_columns_set - actual_columns)
            result["extra_columns"] = list(actual_columns - expected_columns_set)
            result["row_count"] = len(df)
            result["is_valid"] = len(result["missing_columns"]) == 0
            
        except Exception as e:
            result["error"] = str(e)
            logger.error(f"Failed to validate CSV structure: {str(e)}")
        
        return result
    
    async def get_csv_info(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Get basic information about CSV file"""
        file_path = Path(file_path)
        
        info = {
            "exists": file_path.exists(),
            "size_bytes": 0,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "last_modified": None,
            "error": None
        }
        
        if not info["exists"]:
            return info
        
        try:
            # Get file stats
            stat = file_path.stat()
            info["size_bytes"] = stat.st_size
            info["last_modified"] = datetime.fromtimestamp(stat.st_mtime).isoformat()
            
            # Get DataFrame info
            df = await self.read_csv(file_path)
            info["row_count"] = len(df)
            info["column_count"] = len(df.columns)
            info["columns"] = list(df.columns)
            
        except Exception as e:
            info["error"] = str(e)
            logger.error(f"Failed to get CSV info: {str(e)}")
        
        return info
    
    def cleanup_old_backups(self, retention_days: int = 30):
        """Remove old backup files"""
        try:
            cutoff_date = datetime.now().timestamp() - (retention_days * 24 * 3600)
            removed_count = 0
            
            for backup_file in self.backups_dir.glob("*.csv"):
                if backup_file.stat().st_mtime < cutoff_date:
                    backup_file.unlink()
                    removed_count += 1
                    logger.debug(f"Removed old backup: {backup_file}")
            
            if removed_count > 0:
                logger.info(f"Cleaned up {removed_count} old backup files")
            
        except Exception as e:
            logger.error(f"Failed to cleanup old backups: {str(e)}")