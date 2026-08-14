"""
Weather Embeddings Ingestion Script.

Generates vector embeddings for weather documents using sentence-transformers
and stores them in PostgreSQL for RAG retrieval.

Uses:
- sentence-transformers/all-MiniLM-L6-v2 (384-dimensional embeddings)
- Incremental processing (only NULL embeddings)
- 1-to-1 relationship (one embedding per document)
"""

import sys
from typing import Any

from sentence_transformers import SentenceTransformer

# Add homework app to path for lakebase import
sys.path.insert(0, '/Workspace/Users/hspuybroek@gmail.com/homework-app-day-2')
from lakebase import get_connection


# Model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def load_model() -> SentenceTransformer:
    """Load the sentence-transformer model."""
    print(f"Loading model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    print(f"✓ Model loaded (embedding dimension: {EMBEDDING_DIM})")
    return model


def fetch_documents_without_embeddings() -> list[dict[str, Any]]:
    """
    Fetch all weather documents that don't have embeddings yet.
    
    Returns:
        List of dicts with 'id' and 'narrative_text' keys.
    """
    print("\nFetching documents without embeddings...")
    
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT id, narrative_text
                FROM weather_documents
                WHERE embedding IS NULL
                ORDER BY synced_at DESC
            """)
            
            documents = cur.fetchall()
    
    print(f"✓ Found {len(documents)} documents needing embeddings")
    return documents


def generate_embedding(model: SentenceTransformer, text: str) -> list[float]:
    """
    Generate a 384-dimensional embedding for the given text.
    
    Args:
        model: Loaded sentence-transformer model
        text: Text to embed (narrative_text)
    
    Returns:
        List of 384 floats
    """
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def update_document_embedding(doc_id: str, embedding: list[float]) -> None:
    """
    Update the embedding column for a specific document.
    
    Args:
        doc_id: Document ID
        embedding: 384-dimensional vector as Python list
    """
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                UPDATE weather_documents
                SET embedding = %s
                WHERE id = %s
            """, (embedding, doc_id))
            conn.commit()


def main():
    """Main ingestion pipeline."""
    print("=" * 70)
    print("Weather Embeddings Ingestion Pipeline")
    print("=" * 70)
    
    # Step 1: Load model
    model = load_model()
    
    # Step 2: Fetch documents without embeddings
    documents = fetch_documents_without_embeddings()
    
    if not documents:
        print("\n✓ All documents already have embeddings!")
        print("=" * 70)
        return
    
    # Step 3: Generate and update embeddings
    print(f"\nGenerating embeddings for {len(documents)} documents...")
    
    for i, doc in enumerate(documents, 1):
        doc_id = doc['id']
        narrative_text = doc['narrative_text']
        
        # Generate embedding
        embedding = generate_embedding(model, narrative_text)
        
        # Validate dimension
        if len(embedding) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dim embedding, got {len(embedding)}"
            )
        
        # Update database
        update_document_embedding(doc_id, embedding)
        
        # Progress indicator
        if i % 10 == 0 or i == len(documents):
            print(f"  Progress: {i}/{len(documents)} documents embedded")
    
    # Summary
    print("\n" + "=" * 70)
    print(f"✓ Generated and updated embeddings for {len(documents)} documents.")
    print("=" * 70)


if __name__ == "__main__":
    main()
