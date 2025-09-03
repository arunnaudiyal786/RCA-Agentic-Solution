"""
Vector Service for historical ticket search and similarity matching
Uses ChromaDB for vector storage and retrieval
"""

import asyncio
import logging
import pandas as pd
from typing import Dict, List, Any, Optional
from pathlib import Path
import json

try:
    import chromadb
    from chromadb.config import Settings
except ImportError:
    chromadb = None
    print("ChromaDB not installed. Run: pip install chromadb")

from ..utils.embeddings_utils import generate_embedding

logger = logging.getLogger(__name__)

class VectorService:
    """Service for managing historical ticket vectors and similarity search"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.client = None
        self.collection = None
        self.collection_name = config.get("chroma_collection_name", "historical_tickets")
        self.persist_directory = config.get("chroma_persist_directory", "./data/vector_db")
        
        self.setup_chroma()
    
    def setup_chroma(self):
        """Setup ChromaDB client and collection"""
        if chromadb is None:
            logger.error("ChromaDB not available - vector search will be disabled")
            return
        
        try:
            # Create persist directory
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
            
            # Initialize ChromaDB client with persistence
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(allow_reset=True, anonymized_telemetry=False)
            )
            
            # Get or create collection
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
                logger.info(f"Connected to existing collection: {self.collection_name}")
            except:
                # Create new collection
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Historical Jira tickets for CSV operations"}
                )
                logger.info(f"Created new collection: {self.collection_name}")
            
            # Check collection size
            count = self.collection.count()
            logger.info(f"Collection contains {count} documents")
            
            if count == 0:
                logger.warning("Collection is empty - consider indexing historical tickets")
        
        except Exception as e:
            logger.error(f"Failed to setup ChromaDB: {str(e)}")
            self.client = None
            self.collection = None
    
    async def index_historical_tickets(self, tickets_file: Path) -> bool:
        """Index historical tickets from CSV file"""
        if not self.collection:
            logger.error("ChromaDB collection not available")
            return False
        
        try:
            # Load historical tickets
            df = pd.read_csv(tickets_file)
            logger.info(f"Loading {len(df)} historical tickets for indexing")
            
            # Process tickets in batches
            batch_size = 50
            total_indexed = 0
            
            for i in range(0, len(df), batch_size):
                batch = df.iloc[i:i + batch_size]
                
                # Prepare batch data
                documents = []
                metadatas = []
                ids = []
                embeddings = []
                
                for _, row in batch.iterrows():
                    # Create document text for embedding
                    doc_text = f"{row['summary']} {row['description']} {row.get('resolution', '')}"
                    documents.append(doc_text)
                    
                    # Create metadata
                    records_affected = row.get("records_affected", 0)
                    # Handle NaN values
                    if pd.isna(records_affected):
                        records_affected = 0
                    
                    metadata = {
                        "ticket_id": str(row["ticket_id"]),
                        "ticket_type": str(row.get("ticket_type", "")),
                        "priority": str(row.get("priority", "")),
                        "status": str(row.get("status", "")),
                        "operation_type": str(row.get("operation_type", "")),
                        "affected_tables": str(row.get("affected_tables", "")),
                        "records_affected": int(records_affected),
                        "created_date": str(row.get("created_date", "")),
                        "resolved_date": str(row.get("resolved_date", "")),
                    }
                    metadatas.append(metadata)
                    ids.append(f"ticket_{row['ticket_id']}")
                    
                    # Generate embedding
                    embedding = await generate_embedding(doc_text)
                    embeddings.append(embedding)
                
                # Add batch to collection
                self.collection.add(
                    documents=documents,
                    metadatas=metadatas,
                    ids=ids,
                    embeddings=embeddings
                )
                
                total_indexed += len(batch)
                logger.info(f"Indexed {total_indexed}/{len(df)} tickets")
            
            logger.info(f"Successfully indexed {total_indexed} historical tickets")
            return True
            
        except Exception as e:
            logger.error(f"Failed to index historical tickets: {str(e)}")
            return False
    
    async def search_similar_tickets(self,
                                   query_embedding: List[float],
                                   filters: Optional[Dict[str, Any]] = None,
                                   top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar historical tickets"""
        if not self.collection:
            logger.warning("ChromaDB collection not available - returning empty results")
            return []
        
        try:
            # Build where clause from filters
            where_clause = None
            if filters:
                where_conditions = []
                
                if "operation_type" in filters and filters["operation_type"]:
                    where_conditions.append({"operation_type": {"$eq": filters["operation_type"]}})
                
                if "affected_tables" in filters and filters["affected_tables"]:
                    # Handle multiple tables
                    tables = filters["affected_tables"]
                    if isinstance(tables, list):
                        table_conditions = []
                        for table in tables:
                            table_conditions.append({"affected_tables": {"$eq": table}})
                        if len(table_conditions) == 1:
                            where_conditions.append(table_conditions[0])
                        elif len(table_conditions) > 1:
                            where_conditions.append({"$or": table_conditions})
                    else:
                        where_conditions.append({"affected_tables": {"$eq": str(tables)}})
                
                if where_conditions:
                    if len(where_conditions) == 1:
                        where_clause = where_conditions[0]
                    else:
                        where_clause = {"$and": where_conditions}
            
            # Search for similar tickets
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )
            
            # Process results
            similar_tickets = []
            if results["ids"] and len(results["ids"]) > 0:
                for i in range(len(results["ids"][0])):
                    ticket = {
                        "id": results["ids"][0][i],
                        "document": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "similarity_score": 1 - results["distances"][0][i],  # Convert distance to similarity
                    }
                    
                    # Add ticket details from metadata
                    metadata = ticket["metadata"]
                    ticket.update({
                        "ticket_id": metadata.get("ticket_id"),
                        "ticket_type": metadata.get("ticket_type"),
                        "priority": metadata.get("priority"),
                        "status": metadata.get("status"),
                        "operation_type": metadata.get("operation_type"),
                        "affected_tables": metadata.get("affected_tables"),
                        "records_affected": metadata.get("records_affected", 0),
                        "created_date": metadata.get("created_date"),
                        "resolved_date": metadata.get("resolved_date"),
                    })
                    
                    similar_tickets.append(ticket)
            
            logger.info(f"Found {len(similar_tickets)} similar tickets")
            return similar_tickets
            
        except Exception as e:
            logger.error(f"Failed to search similar tickets: {str(e)}")
            return []
    
    async def search_by_text(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search tickets by text query"""
        if not query_text.strip():
            return []
        
        try:
            # Generate embedding for query
            query_embedding = await generate_embedding(query_text)
            
            # Search using embedding
            return await self.search_similar_tickets(
                query_embedding=query_embedding,
                top_k=top_k
            )
            
        except Exception as e:
            logger.error(f"Failed to search by text: {str(e)}")
            return []
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        if not self.collection:
            return {"error": "Collection not available"}
        
        try:
            count = self.collection.count()
            
            # Get sample of metadata to understand data distribution
            if count > 0:
                sample_results = self.collection.get(
                    limit=min(100, count),
                    include=["metadatas"]
                )
                
                # Analyze metadata
                operation_types = {}
                ticket_types = {}
                priorities = {}
                
                if sample_results["metadatas"]:
                    for metadata in sample_results["metadatas"]:
                        op_type = metadata.get("operation_type", "unknown")
                        operation_types[op_type] = operation_types.get(op_type, 0) + 1
                        
                        t_type = metadata.get("ticket_type", "unknown")
                        ticket_types[t_type] = ticket_types.get(t_type, 0) + 1
                        
                        priority = metadata.get("priority", "unknown")
                        priorities[priority] = priorities.get(priority, 0) + 1
                
                return {
                    "total_tickets": count,
                    "operation_types": operation_types,
                    "ticket_types": ticket_types,
                    "priorities": priorities,
                    "collection_name": self.collection_name,
                    "persist_directory": str(self.persist_directory)
                }
            else:
                return {
                    "total_tickets": 0,
                    "collection_name": self.collection_name,
                    "persist_directory": str(self.persist_directory)
                }
                
        except Exception as e:
            logger.error(f"Failed to get collection stats: {str(e)}")
            return {"error": str(e)}
    
    async def add_ticket(self, ticket_data: Dict[str, Any]) -> bool:
        """Add a single ticket to the collection"""
        if not self.collection:
            return False
        
        try:
            # Create document text
            doc_text = f"{ticket_data.get('summary', '')} {ticket_data.get('description', '')} {ticket_data.get('resolution', '')}"
            
            # Generate embedding
            embedding = await generate_embedding(doc_text)
            
            # Prepare metadata
            records_affected = ticket_data.get("records_affected", 0)
            # Handle NaN values
            if pd.isna(records_affected):
                records_affected = 0
                
            metadata = {
                "ticket_id": str(ticket_data.get("ticket_id", "")),
                "ticket_type": str(ticket_data.get("ticket_type", "")),
                "priority": str(ticket_data.get("priority", "")),
                "status": str(ticket_data.get("status", "")),
                "operation_type": str(ticket_data.get("operation_type", "")),
                "affected_tables": str(ticket_data.get("affected_tables", "")),
                "records_affected": int(records_affected),
            }
            
            # Add to collection
            self.collection.add(
                documents=[doc_text],
                metadatas=[metadata],
                ids=[f"ticket_{ticket_data.get('ticket_id')}"],
                embeddings=[embedding]
            )
            
            logger.info(f"Added ticket {ticket_data.get('ticket_id')} to collection")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add ticket: {str(e)}")
            return False
    
    def delete_collection(self) -> bool:
        """Delete the entire collection (use with caution)"""
        if not self.client:
            return False
        
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = None
            logger.info(f"Deleted collection: {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete collection: {str(e)}")
            return False
    
    def reset_collection(self) -> bool:
        """Reset collection (delete and recreate)"""
        try:
            # Delete existing collection
            if self.collection:
                self.delete_collection()
            
            # Recreate collection
            if self.client:
                self.collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Historical Jira tickets for CSV operations"}
                )
                logger.info(f"Reset collection: {self.collection_name}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to reset collection: {str(e)}")
            return False


# Factory function
def create_vector_service(config: Dict[str, Any]) -> VectorService:
    """Create a new vector service instance"""
    return VectorService(config)