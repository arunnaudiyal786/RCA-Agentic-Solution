#!/usr/bin/env python3
"""
Setup Vector Database Script
Initializes ChromaDB and indexes historical tickets for similarity search
"""

import asyncio
import sys
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))

from config import settings
from src.services.vector_service import VectorService

console = Console()

async def main():
    """Main setup function"""
    
    console.print("[bold green]🔧 Setting up Vector Database for CSV Research Agent[/bold green]")
    console.print("=" * 70)
    
    # Check if historical tickets file exists
    historical_file = settings.historical_dir / "historical_tickets.csv"
    if not historical_file.exists():
        console.print("[red]❌ Error: Historical tickets file not found[/red]")
        console.print(f"   Expected: {historical_file}")
        console.print("[yellow]   Please run: python scripts/generate_synthetic_data.py[/yellow]")
        return
    
    try:
        # Create vector service configuration
        config = {
            "chroma_persist_directory": str(settings.chroma_persist_directory),
            "chroma_collection_name": settings.chroma_collection_name,
        }
        
        console.print(f"📁 Vector DB Directory: {settings.chroma_persist_directory}")
        console.print(f"📊 Collection Name: {settings.chroma_collection_name}")
        
        # Initialize vector service
        console.print("\n🔄 Initializing Vector Service...")
        vector_service = VectorService(config)
        
        if not vector_service.collection:
            console.print("[red]❌ Failed to initialize ChromaDB collection[/red]")
            return
        
        # Check current collection status
        stats = vector_service.get_collection_stats()
        current_count = stats.get("total_tickets", 0)
        
        console.print(f"\n📊 Current Collection Status:")
        console.print(f"   Documents: {current_count}")
        
        if current_count > 0:
            console.print(f"   Operation Types: {stats.get('operation_types', {})}")
            console.print(f"   Ticket Types: {stats.get('ticket_types', {})}")
            console.print(f"   Priorities: {stats.get('priorities', {})}")
            
            # Ask if user wants to reset
            from rich.prompt import Confirm
            if Confirm.ask("Collection already contains data. Reset and reindex?"):
                console.print("🔄 Resetting collection...")
                vector_service.reset_collection()
            else:
                console.print("[yellow]Keeping existing data. Exiting.[/yellow]")
                return
        
        # Index historical tickets
        console.print(f"\n📚 Indexing historical tickets from: {historical_file}")
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task("Indexing historical tickets...", total=100)
            
            # Start indexing
            success = await vector_service.index_historical_tickets(historical_file)
            
            progress.update(task, completed=100)
        
        if success:
            # Get updated stats
            updated_stats = vector_service.get_collection_stats()
            indexed_count = updated_stats.get("total_tickets", 0)
            
            console.print(f"\n[green]✅ Successfully indexed {indexed_count} historical tickets![/green]")
            
            # Display statistics
            console.print("\n📊 Collection Statistics:")
            console.print(f"   Total Documents: {indexed_count}")
            
            if updated_stats.get("operation_types"):
                console.print("   Operation Types:")
                for op_type, count in updated_stats["operation_types"].items():
                    console.print(f"     {op_type}: {count}")
            
            if updated_stats.get("ticket_types"):
                console.print("   Ticket Types:")
                for t_type, count in updated_stats["ticket_types"].items():
                    console.print(f"     {t_type}: {count}")
            
            # Test search functionality
            console.print("\n🔍 Testing search functionality...")
            
            test_queries = [
                "add new employee",
                "update salary information", 
                "project management tasks"
            ]
            
            for query in test_queries:
                console.print(f"\n   Testing query: '{query}'")
                
                try:
                    results = await vector_service.search_by_text(query, top_k=3)
                    
                    if results:
                        console.print(f"   Found {len(results)} similar tickets:")
                        for i, result in enumerate(results[:2], 1):
                            similarity = result.get("similarity_score", 0)
                            ticket_id = result.get("ticket_id", "unknown")
                            console.print(f"     {i}. {ticket_id} (similarity: {similarity:.2f})")
                    else:
                        console.print("   No results found")
                        
                except Exception as e:
                    console.print(f"   [red]Search failed: {str(e)}[/red]")
            
            console.print("\n[bold green]🎉 Vector database setup completed successfully![/bold green]")
            console.print("\n📝 Next steps:")
            console.print("1. Run: python main.py demo")
            console.print("2. Or run: python scripts/run_workflow.py")
            
        else:
            console.print("[red]❌ Failed to index historical tickets[/red]")
            console.print("Check the logs for detailed error information.")
    
    except Exception as e:
        console.print(f"[red]💥 Unexpected error: {str(e)}[/red]")
        console.print("Check that ChromaDB is properly installed and accessible.")

if __name__ == "__main__":
    asyncio.run(main())