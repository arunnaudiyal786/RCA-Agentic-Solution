"""
Configuration management for CSV Research Agent
"""
import os
from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """Application settings with environment variable support"""
    
    # LangSmith Configuration
    langchain_tracing_v2: bool = Field(default=True, env="LANGCHAIN_TRACING_V2")
    langchain_endpoint: str = Field(default="https://api.smith.langchain.com", env="LANGCHAIN_ENDPOINT")
    langchain_api_key: Optional[str] = Field(default=None, env="LANGCHAIN_API_KEY")
    langchain_project: str = Field(default="csv-research-agent", env="LANGCHAIN_PROJECT")
    
    # OpenAI Configuration
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    
    # Jira Configuration
    jira_url: Optional[str] = Field(default=None, env="JIRA_URL")
    jira_username: Optional[str] = Field(default=None, env="JIRA_USERNAME")
    jira_api_token: Optional[str] = Field(default=None, env="JIRA_API_TOKEN")
    
    # Vector Database Configuration
    chroma_persist_directory: Path = Field(default=Path("./data/vector_db"), env="CHROMA_PERSIST_DIRECTORY")
    chroma_collection_name: str = Field(default="historical_tickets", env="CHROMA_COLLECTION_NAME")
    
    # Application Configuration
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    max_retries: int = Field(default=3, env="MAX_RETRIES")
    backup_retention_days: int = Field(default=30, env="BACKUP_RETENTION_DAYS")
    
    # File Paths
    data_dir: Path = Path("./data")
    csv_files_dir: Path = data_dir / "csv_files"
    metadata_dir: Path = data_dir / "metadata"
    historical_dir: Path = data_dir / "historical"
    backups_dir: Path = data_dir / "backups"
    logs_dir: Path = Path("./logs")
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore"
    }

# Global settings instance
settings = Settings()
