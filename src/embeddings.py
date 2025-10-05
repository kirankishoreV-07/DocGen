"""
Chunking and embedding system for code context retrieval.
Creates embeddings for code chunks and builds FAISS index for similarity search.
"""

import json
import hashlib
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import faiss
from sentence_transformers import SentenceTransformer

from models import Symbol


class CodeChunk:
    """Represents a chunk of code with metadata for embedding."""
    
    def __init__(self, 
                 chunk_id: str,
                 content: str,
                 symbol: Symbol,
                 chunk_type: str = "symbol",
                 metadata: Optional[Dict] = None):
        self.chunk_id = chunk_id
        self.content = content
        self.symbol = symbol
        self.chunk_type = chunk_type  # "symbol", "context", "usage"
        self.metadata = metadata or {}
        self.embedding: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        """Convert chunk to dictionary for storage."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "symbol_id": self.symbol.id,
            "symbol_name": self.symbol.name,
            "symbol_path": self.symbol.path,
            "chunk_type": self.chunk_type,
            "metadata": self.metadata
        }


class EmbeddingSystem:
    """Manages embeddings and similarity search for code context."""
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Initialize with a code-aware embedding model."""
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # FAISS index for similarity search
        self.index: Optional[faiss.Index] = None
        self.chunks: List[CodeChunk] = []
        self.chunk_lookup: Dict[str, int] = {}  # chunk_id -> index
        
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def create_chunks(self, symbols: List[Symbol]) -> List[CodeChunk]:
        """Create chunks from parsed symbols."""
        chunks = []
        
        for symbol in symbols:
            # Main symbol chunk
            main_chunk = self._create_symbol_chunk(symbol)
            chunks.append(main_chunk)
            
            # Context chunks (if function has complex logic)
            if len(symbol.body_tokens) > 50:
                context_chunks = self._create_context_chunks(symbol)
                chunks.extend(context_chunks)
        
        return chunks
    
    def _create_symbol_chunk(self, symbol: Symbol) -> CodeChunk:
        """Create the main chunk for a symbol."""
        content_parts = []
        
        # Add signature
        content_parts.append(f"Function: {symbol.signature}")
        
        # Add parameters info
        if symbol.parameters:
            content_parts.append("Parameters:")
            for param in symbol.parameters:
                param_desc = f"- {param.name}: {param.type_guess or 'Unknown'}"
                if param.default:
                    param_desc += f" (default: {param.default})"
                content_parts.append(param_desc)
        
        # Add return type
        if symbol.return_guess:
            content_parts.append(f"Returns: {symbol.return_guess}")
        
        # Add exceptions
        if symbol.raises:
            content_parts.append(f"Raises: {', '.join(symbol.raises)}")
        
        # Add existing docstring if available
        if symbol.doc_existing:
            content_parts.append(f"Documentation: {symbol.doc_existing}")
        
        # Add function calls context
        if symbol.calls:
            calls_summary = ', '.join(symbol.calls[:10])
            if len(symbol.calls) > 10:
                calls_summary += "..."
            content_parts.append(f"Calls: {calls_summary}")
        
        # Add body tokens context (first 50 tokens)
        if symbol.body_tokens:
            body_preview = ' '.join(symbol.body_tokens[:50])
            content_parts.append(f"Code context: {body_preview}")
        
        content = '\n'.join(content_parts)
        chunk_id = f"{symbol.id}_main"
        
        return CodeChunk(
            chunk_id=chunk_id,
            content=content,
            symbol=symbol,
            chunk_type="symbol",
            metadata={
                "is_main": True,
                "complexity": len(symbol.body_tokens)
            }
        )
    
    def _create_context_chunks(self, symbol: Symbol) -> List[CodeChunk]:
        """Create additional context chunks for complex functions."""
        chunks = []
        
        # Split body tokens into smaller chunks for complex functions
        body_tokens = symbol.body_tokens
        chunk_size = 30
        
        for i in range(0, len(body_tokens), chunk_size):
            chunk_tokens = body_tokens[i:i + chunk_size]
            chunk_content = f"Code segment from {symbol.name}: {' '.join(chunk_tokens)}"
            
            chunk_id = f"{symbol.id}_context_{i//chunk_size}"
            
            chunk = CodeChunk(
                chunk_id=chunk_id,
                content=chunk_content,
                symbol=symbol,
                chunk_type="context",
                metadata={
                    "is_main": False,
                    "segment_index": i//chunk_size,
                    "token_range": [i, min(i + chunk_size, len(body_tokens))]
                }
            )
            chunks.append(chunk)
        
        return chunks
    
    def build_embeddings(self, chunks: List[CodeChunk]) -> None:
        """Generate embeddings for all chunks."""
        print(f"Generating embeddings for {len(chunks)} chunks...")
        
        # Extract content for embedding
        contents = [chunk.content for chunk in chunks]
        
        # Generate embeddings in batches
        batch_size = 32
        all_embeddings = []
        
        for i in range(0, len(contents), batch_size):
            batch_contents = contents[i:i + batch_size]
            batch_embeddings = self.model.encode(
                batch_contents,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            all_embeddings.append(batch_embeddings)
        
        # Combine all embeddings
        embeddings_matrix = np.vstack(all_embeddings)
        
        # Store embeddings in chunks
        for chunk, embedding in zip(chunks, embeddings_matrix):
            chunk.embedding = embedding
        
        self.chunks = chunks
        
        # Build chunk lookup
        self.chunk_lookup = {chunk.chunk_id: i for i, chunk in enumerate(chunks)}
        
        print(f"Generated embeddings shape: {embeddings_matrix.shape}")
    
    def build_index(self) -> None:
        """Build FAISS index for similarity search."""
        if not self.chunks:
            raise ValueError("No chunks available. Call build_embeddings first.")
        
        print("Building FAISS index...")
        
        # Create embeddings matrix
        embeddings = np.array([chunk.embedding for chunk in self.chunks])
        
        # Create FAISS index (using Inner Product for normalized vectors)
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)
        
        print(f"Built FAISS index with {self.index.ntotal} vectors")
    
    def retrieve_context(self, 
                        query_symbol: Symbol, 
                        k: int = 6) -> List[Tuple[CodeChunk, float]]:
        """Retrieve relevant context chunks for a given symbol."""
        if not self.index:
            raise ValueError("Index not built. Call build_index first.")
        
        # Create query from the symbol
        query_content = self._create_query_content(query_symbol)
        
        # Generate query embedding
        query_embedding = self.model.encode([query_content], normalize_embeddings=True)
        
        # Search for similar chunks
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:  # Valid index
                chunk = self.chunks[idx]
                results.append((chunk, float(score)))
        
        # Filter out self-references and apply scoring weights
        filtered_results = []
        for chunk, score in results:
            if chunk.symbol.id == query_symbol.id:
                continue  # Skip self-references
            
            # Apply scoring weights based on chunk type and metadata
            weighted_score = self._apply_scoring_weights(chunk, query_symbol, score)
            filtered_results.append((chunk, weighted_score))
        
        # Sort by weighted score
        filtered_results.sort(key=lambda x: x[1], reverse=True)
        
        return filtered_results[:k-1]  # Return k-1 since we filtered out self
    
    def _create_query_content(self, symbol: Symbol) -> str:
        """Create query content from a symbol for retrieval."""
        query_parts = []
        
        query_parts.append(f"Function: {symbol.name}")
        
        if symbol.parameters:
            param_types = [p.type_guess or "Unknown" for p in symbol.parameters]
            query_parts.append(f"Parameter types: {', '.join(param_types)}")
        
        if symbol.return_guess:
            query_parts.append(f"Returns: {symbol.return_guess}")
        
        if symbol.calls:
            query_parts.append(f"Uses: {', '.join(symbol.calls[:5])}")
        
        return ' '.join(query_parts)
    
    def _apply_scoring_weights(self, 
                              chunk: CodeChunk, 
                              query_symbol: Symbol, 
                              base_score: float) -> float:
        """Apply scoring weights based on various factors."""
        weight = base_score
        
        # Boost main symbol chunks
        if chunk.chunk_type == "symbol":
            weight *= 1.2
        
        # Boost chunks from same file/module
        if chunk.symbol.path == query_symbol.path:
            weight *= 1.3
        
        # Boost chunks with similar function calls
        query_calls = set(query_symbol.calls)
        chunk_calls = set(chunk.symbol.calls)
        if query_calls and chunk_calls:
            overlap = len(query_calls.intersection(chunk_calls)) / len(query_calls.union(chunk_calls))
            weight *= (1.0 + overlap * 0.5)
        
        # Boost chunks with similar exceptions
        query_exceptions = set(query_symbol.raises)
        chunk_exceptions = set(chunk.symbol.raises)
        if query_exceptions and chunk_exceptions:
            exc_overlap = len(query_exceptions.intersection(chunk_exceptions))
            if exc_overlap > 0:
                weight *= 1.1
        
        return weight
    
    def save_index(self, index_path: Path) -> None:
        """Save the FAISS index and chunks to disk."""
        if not self.index:
            raise ValueError("No index to save. Call build_index first.")
        
        index_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(index_path / "faiss.index"))
        
        # Save chunks metadata
        chunks_data = [chunk.to_dict() for chunk in self.chunks]
        with open(index_path / "chunks.json", 'w') as f:
            json.dump(chunks_data, f, indent=2)
        
        # Save embeddings separately
        embeddings = np.array([chunk.embedding for chunk in self.chunks])
        np.save(index_path / "embeddings.npy", embeddings)
        
        print(f"Saved index to {index_path}")
    
    def load_index(self, index_path: Path, symbols: List[Symbol]) -> None:
        """Load the FAISS index and chunks from disk."""
        if not index_path.exists():
            raise ValueError(f"Index path {index_path} does not exist")
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path / "faiss.index"))
        
        # Load chunks metadata
        with open(index_path / "chunks.json", 'r') as f:
            chunks_data = json.load(f)
        
        # Load embeddings
        embeddings = np.load(index_path / "embeddings.npy")
        
        # Reconstruct chunks (need to match with symbols)
        symbol_lookup = {symbol.id: symbol for symbol in symbols}
        
        self.chunks = []
        for chunk_data, embedding in zip(chunks_data, embeddings):
            symbol = symbol_lookup.get(chunk_data["symbol_id"])
            if symbol:
                chunk = CodeChunk(
                    chunk_id=chunk_data["chunk_id"],
                    content=chunk_data["content"],
                    symbol=symbol,
                    chunk_type=chunk_data["chunk_type"],
                    metadata=chunk_data["metadata"]
                )
                chunk.embedding = embedding
                self.chunks.append(chunk)
        
        # Rebuild lookup
        self.chunk_lookup = {chunk.chunk_id: i for i, chunk in enumerate(self.chunks)}
        
        print(f"Loaded index with {len(self.chunks)} chunks")
    
    def get_stats(self) -> Dict:
        """Get statistics about the embedding system."""
        if not self.chunks:
            return {"status": "empty"}
        
        chunk_types = {}
        for chunk in self.chunks:
            chunk_types[chunk.chunk_type] = chunk_types.get(chunk.chunk_type, 0) + 1
        
        symbol_paths = set(chunk.symbol.path for chunk in self.chunks)
        
        return {
            "total_chunks": len(self.chunks),
            "chunk_types": chunk_types,
            "unique_symbols": len(set(chunk.symbol.id for chunk in self.chunks)),
            "unique_files": len(symbol_paths),
            "embedding_dim": self.embedding_dim,
            "index_size": self.index.ntotal if self.index else 0
        }
