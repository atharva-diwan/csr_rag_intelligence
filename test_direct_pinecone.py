#!/usr/bin/env python
"""Test direct Pinecone API without LlamaIndex"""

from backend import settings
from pinecone import Pinecone
from openai import OpenAI
import time

print("=== Direct Pinecone API Test (No LlamaIndex) ===\n")

# Initialize clients
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX_NAME)
openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)

# Create test namespace
namespace = f"direct_test_{int(time.time())}"
print(f"Test namespace: {namespace}\n")

# Create a test embedding
print("Creating embedding with OpenAI...")
response = openai_client.embeddings.create(
    model="text-embedding-3-small",
    input="This is a direct test of Pinecone vector upload"
)
embedding = response.data[0].embedding
print(f"✓ Embedding created, dimension: {len(embedding)}\n")

# Upload directly to Pinecone
print(f"Uploading vector to Pinecone namespace '{namespace}'...")
try:
    index.upsert(
        vectors=[
            {
                "id": "test-vector-1",
                "values": embedding,
                "metadata": {"text": "Direct test", "source": "manual"}
            }
        ],
        namespace=namespace
    )
    print("✓ Vector uploaded\n")

    # Wait briefly
    print("Waiting 3 seconds...")
    time.sleep(3)

    # Check stats
    print("\n=== Checking Stats ===")
    stats = index.describe_index_stats()
    print(f"Total vectors: {stats.get('total_vector_count', 0)}")
    print(f"Namespaces: {list(stats.get('namespaces', {}).keys())}")

    if namespace in stats.get('namespaces', {}):
        print(f"✓ Namespace '{namespace}' FOUND!")
        print(f"  Vectors: {stats['namespaces'][namespace].get('vector_count', 0)}")
    else:
        print(f"✗ Namespace '{namespace}' NOT in stats yet")
        print("  (May take a few minutes to appear in stats)")

    # Try to query it
    print("\n=== Testing Query ===")
    query_response = index.query(
        vector=embedding,
        top_k=1,
        namespace=namespace,
        include_metadata=True
    )

    if query_response.get('matches'):
        print("✓ Query successful!")
        print(f"  Matches: {len(query_response['matches'])}")
        print(f"  First match ID: {query_response['matches'][0]['id']}")
        print(f"  First match score: {query_response['matches'][0]['score']}")
    else:
        print("✗ Query returned no matches")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
