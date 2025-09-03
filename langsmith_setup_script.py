#!/usr/bin/env python3
"""
LangSmith Setup and Configuration Script
Helps configure LangSmith integration for CSV Research Agent
"""

import os
import sys
from pathlib import Path
from rich.console import Console
from rich.prompt import Prompt, Confirm
from rich.panel import Panel
from rich.table import Table

console = Console()

def check_existing_config():
    """Check existing LangSmith configuration"""
    
    config_status = {}
    
    # Check environment variables
    config_status["api_key"] = os.getenv("LANGCHAIN_API_KEY") is not None
    config_status["tracing"] = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    config_status["project"] = os.getenv("LANGCHAIN_PROJECT", "")
    config_status["endpoint"] = os.getenv("LANGCHAIN_ENDPOINT", "")
    
    # Check .env file
    env_file = Path(".env")
    config_status["env_file_exists"] = env_file.exists()
    
    if env_file.exists():
        env_content = env_file.read_text()
        config_status["env_has_langsmith"] = "LANGCHAIN_API_KEY" in env_content
    else:
        config_status["env_has_langsmith"] = False
    
    return config_status

def display_current_status(config_status):
    """Display current LangSmith configuration status"""
    
    table = Table(title="🔍 Current LangSmith Configuration")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="white")
    table.add_column("Details", style="yellow")
    
    # API Key
    api_status = "✅ Configured" if config_status["api_key"] else "❌ Missing"
    api_details = "Set in environment" if config_status["api_key"] else "Not found"
    table.add_row("API Key", api_status, api_details)
    
    # Tracing
    tracing_status = "✅ Enabled" if config_status["tracing"] else "❌ Disabled"
    tracing_details = "Active" if config_status["tracing"] else "Set LANGCHAIN_TRACING_V2=true"
    table.add_row("Tracing", tracing_status, tracing_details)
    
    # Project
    project_status = "✅ Set" if config_status["project"] else "❌ Using default"
    project_details = config_status["project"] or "csv-research-agent"
    table.add_row("Project", project_status, project_details)
    
    # .env file
    env_status = "✅ Exists" if config_status["env_file_exists"] else "❌ Missing"
    env_details = "LangSmith configured" if config_status["env_has_langsmith"] else "Needs LangSmith config"
    table.add_row(".env File", env_status, env_details)
    
    console.print(table)

def get_langsmith_api_key():
    """Get LangSmith API key from user"""
    
    console.print("\n[bold cyan]🔑 LangSmith API Key Setup[/bold cyan]")
    
    console.print(Panel(
        "To get your LangSmith API key:\n"
        "1. Go to https://smith.langchain.com/\n"
        "2. Sign up or log in\n"
        "3. Go to Settings → API Keys\n"
        "4. Create a new API key\n"
        "5. Copy the key (starts with 'ls__')",
        title="How to Get LangSmith API Key"
    ))
    
    while True:
        api_key = Prompt.ask("\nEnter your LangSmith API key", password=True)
        
        if not api_key:
            console.print("[red]API key cannot be empty[/red]")
            continue
            
        if not api_key.startswith("ls__"):
            console.print("[yellow]Warning: LangSmith API keys typically start with 'ls__'[/yellow]")
            if not Confirm.ask("Continue with this key?"):
                continue
        
        return api_key

def update_env_file(api_key, project_name):
    """Update .env file with LangSmith configuration"""
    
    env_file = Path(".env")
    
    # Read existing content
    existing_content = ""
    if env_file.exists():
        existing_content = env_file.read_text()
    
    # LangSmith configuration block
    langsmith_config = f"""
# LangSmith Configuration
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY={api_key}
LANGCHAIN_PROJECT={project_name}
"""
    
    # Check if LangSmith config already exists
    if "LANGCHAIN_API_KEY" in existing_content:
        # Update existing configuration
        lines = existing_content.split('\n')
        updated_lines = []
        
        langsmith_section = False
        
        for line in lines:
            if line.startswith("# LangSmith Configuration"):
                langsmith_section = True
                updated_lines.append("# LangSmith Configuration")
                updated_lines.append(f"LANGCHAIN_TRACING_V2=true")
                updated_lines.append(f"LANGCHAIN_ENDPOINT=https://api.smith.langchain.com")
                updated_lines.append(f"LANGCHAIN_API_KEY={api_key}")
                updated_lines.append(f"LANGCHAIN_PROJECT={project_name}")
                continue
            elif langsmith_section and line.startswith("LANGCHAIN_"):
                continue  # Skip old LangSmith lines
            elif langsmith_section and (line.strip() == "" or not line.startswith("LANGCHAIN_")):
                langsmith_section = False
                updated_lines.append(line)
            else:
                updated_lines.append(line)
        
        new_content = '\n'.join(updated_lines)
    else:
        # Add new configuration
        new_content = existing_content.rstrip() + langsmith_config
    
    # Write updated content
    env_file.write_text(new_content)
    console.print(f"✅ Updated {env_file}")

def test_langsmith_connection(api_key, project_name):
    """Test LangSmith connection"""
    
    console.print("\n[cyan]🧪 Testing LangSmith connection...[/cyan]")
    
    try:
        # Set environment variables temporarily
        original_values = {}
        env_vars = {
            "LANGCHAIN_TRACING_V2": "true",
            "LANGCHAIN_API_KEY": api_key,
            "LANGCHAIN_PROJECT": project_name,
            "LANGCHAIN_ENDPOINT": "https://api.smith.langchain.com"
        }
        
        for key, value in env_vars.items():
            original_values[key] = os.getenv(key)
            os.environ[key] = value
        
        # Test connection
        from langsmith import Client
        
        client = Client()
        
        # Try to list projects or runs
        projects = list(client.list_projects(limit=1))
        
        console.print("✅ [green]LangSmith connection successful![/green]")
        console.print(f"🔗 Your traces will appear at: https://smith.langchain.com/o/default/projects/p/{project_name}")
        
        return True
        
    except ImportError:
        console.print("❌ [red]LangSmith library not installed. Run: pip install langsmith[/red]")
        return False
    except Exception as e:
        console.print(f"❌ [red]LangSmith connection failed: {str(e)}[/red]")
        console.print("Check your API key and internet connection")
        return False
    finally:
        # Restore original environment variables
        for key, original_value in original_values.items():
            if original_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = original_value

def setup_langsmith_integration():
    """Main setup function"""
    
    console.print("[bold green]🚀 LangSmith Integration Setup for CSV Research Agent[/bold green]")
    console.print("=" * 70)
    
    # Check current status
    console.print("\n[cyan]Checking current configuration...[/cyan]")
    config_status = check_existing_config()
    display_current_status(config_status)
    
    # If already configured, ask if user wants to reconfigure
    if config_status["api_key"] and config_status["tracing"]:
        console.print("\n[green]✅ LangSmith appears to be already configured![/green]")
        
        if not Confirm.ask("Do you want to reconfigure?", default=False):
            console.print("Configuration unchanged.")
            return
    
    # Get API key
    api_key = get_langsmith_api_key()
    
    # Get project name
    current_project = config_status.get("project", "") or "csv-research-agent"
    project_name = Prompt.ask(
        f"\nEnter LangSmith project name", 
        default=current_project
    )
    
    # Update .env file
    console.print("\n[cyan]📝 Updating configuration...[/cyan]")
    update_env_file(api_key, project_name)
    
    # Test connection
    if test_langsmith_connection(api_key, project_name):
        console.print("\n[bold green]🎉 LangSmith setup completed successfully![/bold green]")
        
        console.print("\n[bold cyan]📋 Next Steps:[/bold cyan]")
        console.print("1. Run: python main.py demo")
        console.print("2. Check traces in LangSmith dashboard")
        console.print("3. Use: python main.py langsmith-status to verify")
        
        console.print(f"\n🔗 [link=https://smith.langchain.com/o/default/projects/p/{project_name}]Open LangSmith Dashboard[/link]")
    else:
        console.print("\n[yellow]⚠️ Setup completed but connection test failed[/yellow]")
        console.print("Please verify your API key and try again")

def main():
    """Main function"""
    try:
        setup_langsmith_integration()
    except KeyboardInterrupt:
        console.print("\n[yellow]Setup cancelled by user[/yellow]")
    except Exception as e:
        console.print(f"\n[red]Setup failed: {str(e)}[/red]")

if __name__ == "__main__":
    main()