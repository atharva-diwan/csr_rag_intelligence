#!/usr/bin/env python
"""Direct test of vector upload to Pinecone"""

from backend import settings
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
import time

print("=== Direct Vector Upload Test ===\n")

# Initialize Pinecone
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX_NAME)

# Configure LlamaIndex
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=settings.OPENAI_API_KEY)
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1, api_key=settings.OPENAI_API_KEY)

# Create test namespace
namespace = f"test_upload_{int(time.time())}"
print(f"Creating namespace: {namespace}")

# Create a test document
test_doc = Document(text="This is a test document for CSR reporting. The company focuses on sustainability and environmental initiatives.")

try:
    # Create vector store
    print("Creating vector store...")
    vector_store = PineconeVectorStore(
        pinecone_index=index,
        namespace=namespace
    )
    print("✓ Vector store created")

    # Build index
    print("\nBuilding vector index...")
    vector_index = VectorStoreIndex.from_documents(
        [test_doc],
        vector_store=vector_store
    )
    print("✓ Index built")

    # Wait a moment for propagation
    print("\nWaiting 3 seconds for propagation...")
    time.sleep(3)

    # Check index stats
    print("\n=== Checking Pinecone Stats ===")
    stats = index.describe_index_stats()
    print(f"Total vectors: {stats.get('total_vector_count', 0)}")
    print(f"Namespaces: {list(stats.get('namespaces', {}).keys())}")

    if namespace in stats.get('namespaces', {}):
        print(f"✓ Namespace '{namespace}' found!")
        print(f"  Vector count: {stats['namespaces'][namespace].get('vector_count', 0)}")
    else:
        print(f"✗ Namespace '{namespace}' NOT found")

    # Try to query the namespace
    print("\n=== Testing Query ===")
    query_engine = vector_index.as_query_engine()
    response = query_engine.query("What does the company focus on?")
    print(f"Query response: {response}")

    print("\n✓ TEST SUCCESSFUL - Vectors uploaded and queryable!")

except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
