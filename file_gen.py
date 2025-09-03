#!/usr/bin/env python3
"""
Project Structure Generator for CSV Research Agent
Creates the complete file structure and blank files for the LangGraph solution
"""

import os
from pathlib import Path
from typing import Dict, List

def create_directory_structure() -> Dict[str, List[str]]:
    """Define the complete project structure"""
    return {
        "": [
            ".env.example",
            ".gitignore", 
            "requirements.txt",
            "README.md",
            "main.py",
            "config.py"
        ],
        "src": [],
        "src/agents": [
            "__init__.py",
            "base_agent.py",
            "planning_agent.py",
            "csv_inspector_agent.py", 
            "execution_agent.py",
            "validation_agent.py"
        ],
        "src/core": [
            "__init__.py",
            "state.py",
            "workflow.py",
            "graph_builder.py"
        ],
        "src/services": [
            "__init__.py",
            "csv_service.py",
            "vector_service.py",
            "jira_service.py",
            "backup_service.py",
            "validation_service.py"
        ],
        "src/models": [
            "__init__.py",
            "ticket_models.py",
            "csv_models.py",
            "plan_models.py",
            "execution_models.py"
        ],
        "src/utils": [
            "__init__.py",
            "file_utils.py",
            "logging_utils.py",
            "embeddings_utils.py",
            "validation_utils.py"
        ],
        "data": [],
        "data/csv_files": [
            ".gitkeep"
        ],
        "data/metadata": [
            "csv_schemas.json",
            "business_rules.json"
        ],
        "data/historical": [
            "historical_tickets.csv"
        ],
        "data/backups": [
            ".gitkeep"
        ],
        "notebooks": [
            "data_exploration.ipynb",
            "agent_testing.ipynb"
        ],
        "tests": [
            "__init__.py",
            "conftest.py"
        ],
        "tests/unit": [
            "__init__.py",
            "test_agents.py",
            "test_services.py",
            "test_models.py"
        ],
        "tests/integration": [
            "__init__.py",
            "test_workflow.py",
            "test_end_to_end.py"
        ],
        "scripts": [
            "generate_synthetic_data.py",
            "setup_vector_db.py",
            "run_workflow.py"
        ],
        "logs": [
            ".gitkeep"
        ],
        "docs": [
            "architecture.md",
            "api_reference.md",
            "deployment.md"
        ]
    }

def create_file_contents() -> Dict[str, str]:
    """Define initial content for key files"""
    return {
        ".env.example": '''# LangSmith Configuration
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=your_langsmith_api_key_here
LANGCHAIN_PROJECT=csv-research-agent

# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Jira Configuration (Optional)
JIRA_URL=https://your-company.atlassian.net
JIRA_USERNAME=your_username
JIRA_API_TOKEN=your_api_token

# Vector Database Configuration
CHROMA_PERSIST_DIRECTORY=./data/vector_db
CHROMA_COLLECTION_NAME=historical_tickets

# Application Configuration
LOG_LEVEL=INFO
MAX_RETRIES=3
BACKUP_RETENTION_DAYS=30
''',
        
        ".gitignore": '''# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
env/
ENV/

# Environment Variables
.env

# IDE
.vscode/
.idea/
*.swp
*.swo

# Jupyter
.ipynb_checkpoints/

# Logs
logs/*.log

# Data (except samples)
data/csv_files/*.csv
!data/csv_files/sample_*.csv
data/backups/*
!data/backups/.gitkeep
data/vector_db/

# OS
.DS_Store
Thumbs.db
''',

        "requirements.txt": '''# Core LangGraph and LangChain
langgraph>=0.2.0
langchain>=0.1.0
langchain-openai>=0.1.0
langsmith>=0.1.0

# Data Processing
pandas>=2.0.0
numpy>=1.24.0
openpyxl>=3.1.0

# Vector Database
chromadb>=0.4.0
sentence-transformers>=2.2.0

# HTTP and API
requests>=2.31.0
aiohttp>=3.9.0

# Validation and Serialization
pydantic>=2.0.0
marshmallow>=3.20.0

# Utilities
python-dotenv>=1.0.0
click>=8.1.0
rich>=13.0.0
tqdm>=4.65.0

# Testing
pytest>=7.4.0
pytest-asyncio>=0.21.0
pytest-mock>=3.11.0

# Development
black>=23.0.0
isort>=5.12.0
flake8>=6.0.0
mypy>=1.5.0
''',

        "README.md": '''# CSV Research Agent with LangGraph

An enterprise-grade research agent built with LangGraph that processes Jira tickets to insert/update CSV files using historical context and human-in-the-loop validation.

## Features

- **Planning Agent**: Analyzes tickets and creates resolution plans using historical data
- **CSV Inspector**: Examines CSV files for data integrity and missing information  
- **Execution Agent**: Performs transactional updates with rollback capability
- **Validation Agent**: Verifies changes and ensures data quality
- **Human-in-the-Loop**: Interactive approval workflow
- **LangSmith Integration**: Complete tracing and monitoring

## Quick Start

1. **Setup Environment**
   ```bash
   cp .env.example .env
   # Edit .env with your API keys
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Synthetic Data**
   ```bash
   python scripts/generate_synthetic_data.py
   ```

4. **Run the Workflow**
   ```bash
   python scripts/run_workflow.py
   ```

## Architecture

See [docs/architecture.md](docs/architecture.md) for detailed system design.

## Development

- Run tests: `pytest`
- Format code: `black .`
- Type checking: `mypy src/`

## License

Enterprise License - See LICENSE file
''',

        "config.py": '''"""
Configuration management for CSV Research Agent
"""
import os
from pathlib import Path
from typing import Optional
from pydantic import BaseSettings, Field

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
    
    class Config:
        env_file = ".env"
        case_sensitive = False

# Global settings instance
settings = Settings()
'''
    }

def create_project_structure():
    """Create the complete project directory structure and files"""
    
    print("🚀 Creating CSV Research Agent project structure...")
    
    # Get project structure and file contents
    structure = create_directory_structure()
    contents = create_file_contents()
    
    # Create directories and files
    for directory, files in structure.items():
        # Create directory if it doesn't exist
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)
            print(f"📁 Created directory: {directory}")
        
        # Create files in directory
        for file in files:
            file_path = Path(directory) / file if directory else Path(file)
            
            # Create file with content if available
            if str(file_path) in contents:
                file_path.write_text(contents[str(file_path)])
                print(f"📄 Created file with content: {file_path}")
            else:
                # Create empty file
                file_path.touch()
                print(f"📄 Created empty file: {file_path}")
    
    print("\n✅ Project structure created successfully!")
    print("\n📋 Next Steps:")
    print("1. Copy .env.example to .env and configure your API keys")
    print("2. Install dependencies: pip install -r requirements.txt")
    print("3. Generate synthetic data: python scripts/generate_synthetic_data.py")
    print("4. Run the workflow: python scripts/run_workflow.py")
    
    print("\n🔧 Project Structure:")
    print("├── src/                 # Main source code")
    print("│   ├── agents/          # LangGraph agents")
    print("│   ├── core/            # Core workflow logic")
    print("│   ├── services/        # Business services")
    print("│   ├── models/          # Data models")
    print("│   └── utils/           # Utility functions")
    print("├── data/                # Data files and databases")
    print("├── tests/               # Unit and integration tests")
    print("├── scripts/             # Utility scripts")
    print("├── notebooks/           # Jupyter notebooks")
    print("├── logs/                # Application logs")
    print("└── docs/                # Documentation")

if __name__ == "__main__":
    create_project_structure()