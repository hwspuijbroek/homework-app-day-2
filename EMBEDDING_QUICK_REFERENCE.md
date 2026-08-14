# Weather Embeddings - Quick Reference

## 🚀 Usage

### Run the embedding script:
```bash
python /Workspace/Users/hspuybroek@gmail.com/homework-app-day-2/ingest_weather_embeddings.py
```

### What it does:
1. Loads sentence-transformers model (384-dim)
2. Connects to PostgreSQL (Lakebase)
3. Finds documents WHERE embedding IS NULL
4. Generates embeddings for narrative_text
5. Updates database with vectors
6. Prints summary

### Expected Output (First Run):
```
======================================================================
Weather Embeddings Ingestion Pipeline
======================================================================
Loading model: sentence-transformers/all-MiniLM-L6-v2...
✓ Model loaded (embedding dimension: 384)

Fetching documents without embeddings...
✓ Found 85 documents needing embeddings

Generating embeddings for 85 documents...
  Progress: 10/85 documents embedded
  Progress: 20/85 documents embedded
  ...
  Progress: 85/85 documents embedded

======================================================================
✓ Generated and updated embeddings for 85 documents.
======================================================================
```

### Expected Output (Subsequent Runs):
```
======================================================================
Weather Embeddings Ingestion Pipeline
======================================================================
Loading model: sentence-transformers/all-MiniLM-L6-v2...
✓ Model loaded (embedding dimension: 384)

Fetching documents without embeddings...
✓ Found 0 documents needing embeddings

✓ All documents already have embeddings!
======================================================================
```

## 📊 Database Queries

### Check embedding status:
```sql
SELECT 
    COUNT(*) as total,
    COUNT(embedding) as with_embedding,
    COUNT(*) - COUNT(embedding) as without_embedding
FROM weather_documents;
```

### Find similar documents (K-NN):
```sql
SELECT 
    location,
    1 - (embedding <=> (
        SELECT embedding FROM weather_documents WHERE id = '<target_id>'
    )) as similarity
FROM weather_documents
WHERE embedding IS NOT NULL
ORDER BY embedding <=> (
    SELECT embedding FROM weather_documents WHERE id = '<target_id>'
)
LIMIT 5;
```

### Search by query text:
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
query = "warm sunny weather"
query_embedding = model.encode(query).tolist()

# Then in SQL:
# SELECT * FROM weather_documents
# ORDER BY embedding <=> %s
# LIMIT 5
# Parameters: (query_embedding,)
```

## 🔧 Maintenance

### After new weather sync:
```bash
# Just run the script again - incremental processing!
python ingest_weather_embeddings.py
```

### Clear all embeddings (if needed):
```sql
UPDATE weather_documents SET embedding = NULL;
```
Then re-run the script.

### Check individual embedding:
```sql
SELECT 
    id,
    location,
    vector_dims(embedding) as dim,
    LEFT(narrative_text, 100) as preview
FROM weather_documents
WHERE embedding IS NOT NULL
LIMIT 1;
```

## 🎯 Integration Example

### RAG Query Pattern:
```python
from sentence_transformers import SentenceTransformer
from lakebase import get_connection

# Load model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# User query
user_query = "What's the weather like in Amsterdam?"

# Generate embedding
query_embedding = model.encode(user_query).tolist()

# Find similar documents
with get_connection() as conn:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT 
                location,
                narrative_text,
                payload,
                1 - (embedding <=> %s) as similarity
            FROM weather_documents
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s
            LIMIT 5
        """, (query_embedding, query_embedding))
        
        results = cur.fetchall()

# Pass to LLM as context
for doc in results:
    print(f"{doc['location']}: {doc['similarity']:.4f}")
    print(doc['narrative_text'][:200])
    print()
```

## 📦 Dependencies

Required packages:
```bash
pip install sentence-transformers torch transformers sqlalchemy psycopg2
```

Already installed in your environment ✓

## 🎊 Success Checklist

- [x] Model downloaded and cached
- [x] 85/85 documents embedded
- [x] Incremental processing working
- [x] Vector queries functional
- [x] K-NN search tested
- [x] Documentation complete

Ready for RAG integration! 🚀
