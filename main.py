#!/usr/bin/env python3
"""
Main execution script for CSV Research Agent
Provides CLI interface and demo workflow execution
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
import logging

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from config import settings
from src.core.workflow import create_workflow
from src.core.state import WorkflowStatus, StateManager
from src.utils.logging_utils import setup_logging

console = Console()
logger = logging.getLogger(__name__)

class CSVResearchAgentCLI:
    """Command-line interface for the CSV Research Agent"""
    
    def __init__(self):
        self.setup_logging()
        self.workflow = None
    
    def setup_logging(self):
        """Setup logging configuration"""
        setup_logging(
            level=settings.log_level,
            log_dir=settings.logs_dir
        )
    
    def load_data_files(self) -> tuple[Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Any]]:
        """Load required data files for the workflow"""
        try:
            # Load sample Jira ticket
            with open(settings.data_dir / "sample_ticket.json", "r") as f:
                jira_ticket = json.load(f)
            
            # Load CSV metadata
            with open(settings.metadata_dir / "csv_schemas.json", "r") as f:
                csv_metadata = json.load(f)
            
            # Load business rules
            with open(settings.metadata_dir / "business_rules.json", "r") as f:
                business_rules = json.load(f)
            
            return jira_ticket, csv_metadata, business_rules
            
        except FileNotFoundError as e:
            console.print(f"[red]Error: Required data file not found: {e.filename}[/red]")
            console.print("[yellow]Please run: python scripts/generate_synthetic_data.py[/yellow]")
            sys.exit(1)
        except json.JSONDecodeError as e:
            console.print(f"[red]Error: Invalid JSON in data file: {str(e)}[/red]")
            sys.exit(1)
    
    def display_ticket_info(self, ticket: Dict[str, Any]):
        """Display Jira ticket information in a nice format"""
        table = Table(title="📋 Jira Ticket Information")
        table.add_column("Field", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Ticket ID", ticket.get("ticket_id", "N/A"))
        table.add_row("Summary", ticket.get("summary", "N/A"))
        table.add_row("Type", ticket.get("ticket_type", "N/A"))
        table.add_row("Priority", ticket.get("priority", "N/A"))
        table.add_row("Created", ticket.get("created_date", "N/A"))
        table.add_row("Affected Tables", ticket.get("affected_tables", "N/A"))
        table.add_row("Operation", ticket.get("operation_type", "N/A"))
        
        console.print(table)
        
        # Display description in a panel
        description = ticket.get("description", "No description available")
        console.print(Panel(description, title="📄 Description", expand=False))
    
    def display_workflow_status(self, state: Dict[str, Any]):
        """Display current workflow status"""
        status_color = {
            "initialized": "blue",
            "planning": "yellow",
            "awaiting_approval": "orange",
            "executing": "cyan", 
            "validating": "magenta",
            "completed": "green",
            "failed": "red",
            "cancelled": "gray"
        }
        
        status = state.get("status", "unknown")
        # Handle both string and enum status
        if hasattr(status, 'value'):
            status_str = status.value
        else:
            status_str = str(status)
        
        color = status_color.get(status_str, "white")
        
        console.print(f"\n[{color}]🔄 Workflow Status: {status_str.upper()}[/{color}]")
        
        if state.get("error_message"):
            console.print(f"[red]❌ Error: {state['error_message']}[/red]")
    
    def display_execution_summary(self, state: Dict[str, Any]):
        """Display execution summary"""
        summary = StateManager.get_workflow_summary(state)
        
        table = Table(title="📊 Execution Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Workflow ID", summary["workflow_id"])
        table.add_row("Status", summary["status"])
        table.add_row("Ticket ID", summary["ticket_id"])
        table.add_row("Duration", f"{(summary.get('updated_at', summary['created_at']))}")
        table.add_row("Plan Confidence", f"{summary.get('plan_confidence', 0):.2%}")
        table.add_row("Records Affected", str(summary.get("total_records_affected", 0)))
        
        execution_progress = summary.get("execution_progress", {})
        total_steps = execution_progress.get("total_steps", 0)
        completed_steps = execution_progress.get("completed_steps", 0)
        table.add_row("Steps Progress", f"{completed_steps}/{total_steps}")
        
        console.print(table)
    
    async def run_interactive_demo(self):
        """Run interactive demo workflow"""
        console.print("[bold green]🚀 CSV Research Agent - Interactive Demo[/bold green]\n")
        
        # Load data files
        jira_ticket, csv_metadata, business_rules = self.load_data_files()
        
        # Display ticket information
        self.display_ticket_info(jira_ticket)
        
        # Ask for confirmation
        if not click.confirm("\nProceed with workflow execution?"):
            console.print("[yellow]Demo cancelled.[/yellow]")
            return
        
        # Create workflow configuration
        config = {
            "debug_mode": True,
            "dry_run": False,
            "require_human_approval": True,
            "approval_timeout_minutes": 30,
            "max_retries": 3
        }
        
        # Create workflow instance
        self.workflow = create_workflow(config)
        
        console.print("\n[cyan]🔧 Workflow Graph:[/cyan]")
        console.print(self.workflow.get_workflow_graph())
        
        # Execute workflow with progress tracking
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            
            task = progress.add_task("Executing workflow...", total=None)
            
            try:
                final_state = await self.workflow.execute_workflow(
                    jira_ticket=jira_ticket,
                    csv_metadata=csv_metadata,
                    business_rules=business_rules,
                    config_override=config
                )
                
                try:
                    progress.remove_task(task)
                except KeyError:
                    pass  # Task already removed or doesn't exist
                
                # Display results
                self.display_workflow_status(final_state)
                self.display_execution_summary(final_state)
                
                if final_state["status"] == WorkflowStatus.COMPLETED:
                    console.print("\n[bold green]✅ Workflow completed successfully![/bold green]")
                else:
                    console.print(f"\n[bold red]❌ Workflow failed: {final_state.get('error_message', 'Unknown error')}[/bold red]")
                
            except Exception as e:
                try:
                    progress.remove_task(task)
                except KeyError:
                    pass  # Task already removed or doesn't exist
                console.print(f"\n[bold red]💥 Unexpected error: {str(e)}[/bold red]")
                logger.exception("Workflow execution failed")
    
    async def run_batch_demo(self):
        """Run batch processing demo with multiple tickets"""
        console.print("[bold green]🔄 CSV Research Agent - Batch Demo[/bold green]\n")
        
        # Load data files
        jira_ticket, csv_metadata, business_rules = self.load_data_files()
        
        # Create multiple test tickets (variations of the sample)
        test_tickets = [
            jira_ticket,
            {**jira_ticket, "ticket_id": "CSV-102", "summary": "Update employee salary - Jane Smith"},
            {**jira_ticket, "ticket_id": "CSV-103", "summary": "Add new project - Q4 Marketing Campaign"}
        ]
        
        config = {
            "debug_mode": False,
            "dry_run": True,  # Safe mode for batch processing
            "require_human_approval": False,
            "max_retries": 3
        }
        
        self.workflow = create_workflow(config)
        
        console.print(f"[cyan]Processing {len(test_tickets)} tickets...[/cyan]\n")
        
        results = []
        
        for i, ticket in enumerate(test_tickets, 1):
            console.print(f"[yellow]Processing ticket {i}/{len(test_tickets)}: {ticket['ticket_id']}[/yellow]")
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                
                task = progress.add_task(f"Processing {ticket['ticket_id']}...", total=None)
                
                try:
                    final_state = await self.workflow.execute_workflow(
                        jira_ticket=ticket,
                        csv_metadata=csv_metadata,
                        business_rules=business_rules,
                        config_override=config
                    )
                    
                    results.append(final_state)
                    progress.remove_task(task)
                    
                    status = final_state["status"]
                    if status == WorkflowStatus.COMPLETED:
                        console.print(f"[green]✅ {ticket['ticket_id']} completed[/green]")
                    else:
                        console.print(f"[red]❌ {ticket['ticket_id']} failed[/red]")
                    
                except Exception as e:
                    progress.remove_task(task)
                    console.print(f"[red]💥 {ticket['ticket_id']} error: {str(e)}[/red]")
                    logger.exception(f"Failed to process ticket {ticket['ticket_id']}")
        
        # Display batch summary
        console.print("\n[bold cyan]📊 Batch Processing Summary[/bold cyan]")
        
        summary_table = Table()
        summary_table.add_column("Ticket ID", style="cyan")
        summary_table.add_column("Status", style="white")
        summary_table.add_column("Records Affected", style="green")
        summary_table.add_column("Duration", style="yellow")
        
        for result in results:
            summary = StateManager.get_workflow_summary(result)
            summary_table.add_row(
                summary["ticket_id"],
                summary["status"],
                str(summary.get("total_records_affected", 0)),
                "N/A"  # Would calculate from timestamps in real implementation
            )
        
        console.print(summary_table)


@click.group()
def cli():
    """CSV Research Agent - Enterprise workflow automation for CSV data management"""
    pass

@cli.command()
def demo():
    """Run interactive demo workflow"""
    app = CSVResearchAgentCLI()
    asyncio.run(app.run_interactive_demo())

@cli.command()
def batch():
    """Run batch processing demo"""
    app = CSVResearchAgentCLI()
    asyncio.run(app.run_batch_demo())

@cli.command()
@click.option("--ticket-file", "-t", help="Path to Jira ticket JSON file")
@click.option("--dry-run", is_flag=True, help="Execute in dry-run mode")
@click.option("--debug", is_flag=True, help="Enable debug mode")
def execute(ticket_file: Optional[str], dry_run: bool, debug: bool):
    """Execute workflow for a specific ticket"""
    
    async def run_execution():
        app = CSVResearchAgentCLI()
        
        if ticket_file:
            with open(ticket_file, "r") as f:
                jira_ticket = json.load(f)
        else:
            jira_ticket, _, _ = app.load_data_files()
            jira_ticket = jira_ticket  # Use sample ticket
        
        _, csv_metadata, business_rules = app.load_data_files()
        
        config = {
            "debug_mode": debug,
            "dry_run": dry_run,
            "require_human_approval": not dry_run,
            "max_retries": 3
        }
        
        app.workflow = create_workflow(config)
        
        console.print(f"[cyan]Executing workflow for ticket: {jira_ticket.get('ticket_id', 'unknown')}[/cyan]")
        
        final_state = await app.workflow.execute_workflow(
            jira_ticket=jira_ticket,
            csv_metadata=csv_metadata,
            business_rules=business_rules,
            config_override=config
        )
        
        app.display_workflow_status(final_state)
        app.display_execution_summary(final_state)
    
    asyncio.run(run_execution())

@cli.command()
def status():
    """Show system status and configuration"""
    console.print("[bold green]📊 CSV Research Agent Status[/bold green]\n")
    
    # Display configuration
    config_table = Table(title="⚙️ Configuration")
    config_table.add_column("Setting", style="cyan")
    config_table.add_column("Value", style="white")
    
    config_table.add_row("LangSmith Tracing", str(settings.langchain_tracing_v2))
    config_table.add_row("LangSmith Project", settings.langchain_project)
    config_table.add_row("Log Level", settings.log_level)
    config_table.add_row("Max Retries", str(settings.max_retries))
    config_table.add_row("Data Directory", str(settings.data_dir))
    config_table.add_row("CSV Files Directory", str(settings.csv_files_dir))
    
    console.print(config_table)
    
    # Check data files
    console.print("\n[bold cyan]📁 Data Files Status[/bold cyan]")
    
    data_files = [
        ("Sample Ticket", settings.data_dir / "sample_ticket.json"),
        ("CSV Schemas", settings.metadata_dir / "csv_schemas.json"),
        ("Business Rules", settings.metadata_dir / "business_rules.json"),
        ("Historical Tickets", settings.historical_dir / "historical_tickets.csv"),
        ("Employees CSV", settings.csv_files_dir / "employees.csv"),
        ("Projects CSV", settings.csv_files_dir / "projects.csv"),
        ("Tasks CSV", settings.csv_files_dir / "tasks.csv")
    ]
    
    for name, path in data_files:
        if path.exists():
            console.print(f"[green]✅ {name}: {path}[/green]")
        else:
            console.print(f"[red]❌ {name}: {path} (missing)[/red]")
    
    # Check environment variables
    console.print("\n[bold cyan]🔑 Environment Variables[/bold cyan]")
    env_vars = [
        ("OPENAI_API_KEY", bool(settings.openai_api_key)),
        ("LANGCHAIN_API_KEY", bool(settings.langchain_api_key)),
        ("LANGCHAIN_TRACING_V2", settings.langchain_tracing_v2)
    ]
    
    for var_name, is_set in env_vars:
        status = "✅ Set" if is_set else "❌ Not Set"
        color = "green" if is_set else "red"
        console.print(f"[{color}]{status}: {var_name}[/{color}]")

@cli.command()
def graph():
    """Display workflow graph visualization"""
    config = {"debug_mode": True}
    workflow = create_workflow(config)
    
    console.print("[bold cyan]🔗 Workflow Graph Structure[/bold cyan]\n")
    console.print(workflow.get_workflow_graph())

if __name__ == "__main__":
    cli()