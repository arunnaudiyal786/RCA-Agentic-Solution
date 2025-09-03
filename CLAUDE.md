# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Development
- **Install Dependencies**: `pip install -r requirements.txt`
- **Setup Environment**: `cp .env.example .env` (then edit with API keys)
- **Generate Test Data**: `python scripts/generate_synthetic_data.py`
- **Run Main Workflow**: `python scripts/run_workflow.py`

### Testing and Quality
- **Run Tests**: `pytest`
- **Run Specific Test**: `pytest tests/unit/test_agents.py::TestPlanningAgent::test_create_plan`
- **Integration Tests**: `pytest tests/integration/`
- **Format Code**: `black .`
- **Sort Imports**: `isort .`
- **Lint**: `flake8 .`
- **Type Check**: `mypy src/`

### CLI Interface
- **Interactive Demo**: `python main.py demo`
- **Batch Processing**: `python main.py batch`
- **Execute Specific Ticket**: `python main.py execute -t path/to/ticket.json`
- **System Status**: `python main.py status`
- **View Workflow Graph**: `python main.py graph`

## Architecture Overview

This is a **LangGraph-based CSV Research Agent** that processes Jira tickets to perform CSV data operations with human-in-the-loop validation. The system uses a multi-agent workflow with state management and comprehensive error handling.

### Core Workflow (LangGraph)
The workflow follows this sequence:
1. **Planning Agent** (`src/agents/planning_agent.py`) - Analyzes tickets using historical context
2. **CSV Inspector** (`src/agents/csv_inspector_agent.py`) - Examines target CSV files for data integrity
3. **Human Approval** - Interactive approval workflow with timeout handling
4. **Execution Agent** (`src/agents/execution_agent.py`) - Performs transactional CSV updates with rollback
5. **Validation Agent** (`src/agents/validation_agent.py`) - Verifies changes and data quality

### Key Components

**State Management** (`src/core/state.py`):
- `AgentState` - Central state structure shared across all workflow nodes
- `StateManager` - Utilities for state transitions, checkpoints, and metrics
- Comprehensive type definitions for workflow objects (ResolutionPlan, ExecutionResult, etc.)

**Workflow Orchestration** (`src/core/workflow.py`):
- LangGraph StateGraph with conditional edges and error handling
- Memory persistence via MemorySaver checkpointer
- Traceable execution with LangSmith integration

**Agent Base Class** (`src/agents/base_agent.py`):
- Abstract base with common functionality (retries, performance tracking, error handling)
- Decorators: `@requires_state_fields`, `@track_performance`
- Configuration and dry-run support

### Data Flow
- **Input**: Jira tickets (JSON), CSV metadata schemas, business rules
- **Context**: Historical tickets stored in ChromaDB vector database for similarity matching
- **Output**: Executed CSV modifications with complete audit trail and rollback capability

### Services Layer
- `csv_service.py` - CSV file operations and data manipulation
- `vector_service.py` - ChromaDB integration for historical ticket embeddings
- `backup_service.py` - File backup and restore operations
- `validation_service.py` - Data integrity validation logic
- `jira_service.py` - Jira API integration (placeholder)

### Configuration
- Environment variables defined in `.env` (copy from `.env.example`)
- Settings managed via Pydantic in `config.py`
- LangSmith tracing enabled by default for monitoring and debugging

### File Structure Notes
- `data/` contains CSV files, metadata schemas, business rules, and vector DB
- `scripts/` contains setup and execution utilities
- `notebooks/` has Jupyter notebooks for testing and data exploration
- All agents inherit from `BaseAgent` and implement the `execute()` method