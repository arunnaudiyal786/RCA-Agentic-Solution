# CSV Research Agent with LangGraph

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
