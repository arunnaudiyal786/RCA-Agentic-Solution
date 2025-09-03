"""
Embeddings utilities for text similarity and vector operations
Supports multiple embedding providers with caching
"""

import asyncio
import hashlib
import json
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("sentence-transformers not installed. Run: pip install sentence-transformers")

try:
    from langchain_openai import OpenAIEmbeddings
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("OpenAI embeddings not available")

logger = logging.getLogger(__name__)

class EmbeddingService:
    """Service for generating text embeddings with caching"""
    
    def __init__(self, 
                 provider: str = "sentence_transformers",
                 model_name: str = "all-MiniLM-L6-v2",
                 cache_dir: Optional[Path] = None):
        
        self.provider = provider
        self.model_name = model_name
        self.cache_dir = cache_dir or Path("./data/embeddings_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.model = None
        self.embedding_cache = {}
        
        self._initialize_model()
        self._load_cache()
    
    def _initialize_model(self):
        """Initialize the embedding model"""
        try:
            if self.provider == "sentence_transformers":
                if not SENTENCE_TRANSFORMERS_AVAILABLE:
                    raise ImportError("sentence-transformers not available")
                
                self.model = SentenceTransformer(self.model_name)
                logger.info(f"Initialized SentenceTransformer model: {self.model_name}")
                
            elif self.provider == "openai":
                if not OPENAI_AVAILABLE:
                    raise ImportError("OpenAI embeddings not available")
                
                self.model = OpenAIEmbeddings(model="text-embedding-ada-002")
                logger.info("Initialized OpenAI embeddings")
                
            else:
                raise ValueError(f"Unknown embedding provider: {self.provider}")
                
        except Exception as e:
            logger.error(f"Failed to initialize embedding model: {str(e)}")
            self.model = None
    
    def _load_cache(self):
        """Load embedding cache from disk"""
        cache_file = self.cache_dir / "embeddings_cache.json"
        
        if cache_file.exists():
            try:
                with open(cache_file, "r") as f:
                    self.embedding_cache = json.load(f)
                logger.info(f"Loaded {len(self.embedding_cache)} cached embeddings")
            except Exception as e:
                logger.warning(f"Failed to load embedding cache: {str(e)}")
                self.embedding_cache = {}
    
    def _save_cache(self):
        """Save embedding cache to disk"""
        cache_file = self.cache_dir / "embeddings_cache.json"
        
        try:
            with open(cache_file, "w") as f:
                json.dump(self.embedding_cache, f)
        except Exception as e:
            logger.warning(f"Failed to save embedding cache: {str(e)}")
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text"""
        text_bytes = text.encode('utf-8')
        hash_key = hashlib.md5(text_bytes).hexdigest()
        return f"{self.provider}_{self.model_name}_{hash_key}"
    
    async def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for text with caching"""
        if not text or not text.strip():
            logger.warning("Empty text provided for embedding")
            return []
        
        # Check cache first
        cache_key = self._get_cache_key(text)
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
        
        if not self.model:
            logger.error("Embedding model not initialized")
            return []
        
        try:
            if self.provider == "sentence_transformers":
                # Run in thread pool to avoid blocking
                loop = asyncio.get_event_loop()
                embedding = await loop.run_in_executor(
                    None, 
                    lambda: self.model.encode(text).tolist()
                )
                
            elif self.provider == "openai":
                embedding = await self.model.aembed_query(text)
            
            else:
                raise ValueError(f"Unknown provider: {self.provider}")
            
            # Cache the result
            self.embedding_cache[cache_key] = embedding
            
            # Periodic cache save (every 10 embeddings)
            if len(self.embedding_cache) % 10 == 0:
                self._save_cache()
            
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            return []
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts efficiently"""
        if not texts:
            return []
        
        # Check cache for existing embeddings
        embeddings = []
        uncached_texts = []
        uncached_indices = []
        
        for i, text in enumerate(texts):
            cache_key = self._get_cache_key(text)
            if cache_key in self.embedding_cache:
                embeddings.append(self.embedding_cache[cache_key])
            else:
                embeddings.append(None)  # Placeholder
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # Generate embeddings for uncached texts
        if uncached_texts and self.model:
            try:
                if self.provider == "sentence_transformers":
                    loop = asyncio.get_event_loop()
                    new_embeddings = await loop.run_in_executor(
                        None,
                        lambda: self.model.encode(uncached_texts).tolist()
                    )
                    
                elif self.provider == "openai":
                    new_embeddings = await self.model.aembed_documents(uncached_texts)
                
                else:
                    new_embeddings = []
                
                # Update cache and results
                for i, embedding in enumerate(new_embeddings):
                    original_index = uncached_indices[i]
                    text = uncached_texts[i]
                    cache_key = self._get_cache_key(text)
                    
                    self.embedding_cache[cache_key] = embedding
                    embeddings[original_index] = embedding
                
                # Save cache
                self._save_cache()
                
            except Exception as e:
                logger.error(f"Failed to generate batch embeddings: {str(e)}")
                # Fill missing embeddings with empty lists
                for i in uncached_indices:
                    if embeddings[i] is None:
                        embeddings[i] = []
        
        return embeddings
    
    def calculate_similarity(self, embedding1: List[float], embedding2: List[float]) -> float:
        """Calculate cosine similarity between two embeddings"""
        if not embedding1 or not embedding2:
            return 0.0
        
        if len(embedding1) != len(embedding2):
            logger.error("Embeddings have different dimensions")
            return 0.0
        
        try:
            # Cosine similarity calculation
            import numpy as np
            
            vec1 = np.array(embedding1)
            vec2 = np.array(embedding2)
            
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Failed to calculate similarity: {str(e)}")
            return 0.0
    
    async def find_most_similar(self, 
                              query_text: str, 
                              candidate_texts: List[str],
                              top_k: int = 5) -> List[Dict[str, Any]]:
        """Find most similar texts to query"""
        
        # Generate embedding for query
        query_embedding = await self.generate_embedding(query_text)
        if not query_embedding:
            return []
        
        # Generate embeddings for candidates
        candidate_embeddings = await self.generate_embeddings_batch(candidate_texts)
        
        # Calculate similarities
        similarities = []
        for i, candidate_embedding in enumerate(candidate_embeddings):
            if candidate_embedding:
                similarity = self.calculate_similarity(query_embedding, candidate_embedding)
                similarities.append({
                    "text": candidate_texts[i],
                    "similarity": similarity,
                    "index": i
                })
        
        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities[:top_k]
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        if self.provider == "sentence_transformers" and self.model:
            return self.model.get_sentence_embedding_dimension()
        elif self.provider == "openai":
            return 1536  # OpenAI ada-002 dimension
        else:
            return 0
    
    def cleanup(self):
        """Cleanup resources and save cache"""
        self._save_cache()
        logger.info("Embedding service cleanup completed")


# Global embedding service instance
_embedding_service: Optional[EmbeddingService] = None

def get_embedding_service(provider: str = "sentence_transformers",
                         model_name: str = "all-MiniLM-L6-v2",
                         cache_dir: Optional[Path] = None) -> EmbeddingService:
    """Get or create global embedding service instance"""
    global _embedding_service
    
    if _embedding_service is None:
        _embedding_service = EmbeddingService(
            provider=provider,
            model_name=model_name,
            cache_dir=cache_dir
        )
    
    return _embedding_service

# Convenience functions

async def generate_embedding(text: str, 
                           provider: str = "sentence_transformers",
                           model_name: str = "all-MiniLM-L6-v2") -> List[float]:
    """Generate embedding for a single text"""
    service = get_embedding_service(provider, model_name)
    return await service.generate_embedding(text)

async def generate_embeddings_batch(texts: List[str],
                                  provider: str = "sentence_transformers", 
                                  model_name: str = "all-MiniLM-L6-v2") -> List[List[float]]:
    """Generate embeddings for multiple texts"""
    service = get_embedding_service(provider, model_name)
    return await service.generate_embeddings_batch(texts)

def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts (synchronous)"""
    async def _calc():
        service = get_embedding_service()
        emb1 = await service.generate_embedding(text1)
        emb2 = await service.generate_embedding(text2)
        return service.calculate_similarity(emb1, emb2)
    
    # Run in event loop
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(_calc())
    except RuntimeError:
        # Create new event loop if none exists
        return asyncio.run(_calc())

async def find_most_similar_texts(query: str, 
                                candidates: List[str], 
                                top_k: int = 5) -> List[Dict[str, Any]]:
    """Find most similar texts to query"""
    service = get_embedding_service()
    return await service.find_most_similar(query, candidates, top_k)