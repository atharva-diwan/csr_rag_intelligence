#!/usr/bin/env python
"""Test LlamaIndex with explicit vector persistence check"""

from backend import settings
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, Document, Settings, StorageContext
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
import time

print("=== LlamaIndex Pinecone Integration Test ===\n")

# Initialize
pc = Pinecone(api_key=settings.PINECONE_API_KEY)
pinecone_index = pc.Index(settings.PINECONE_INDEX_NAME)

Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=settings.OPENAI_API_KEY)
Settings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1, api_key=settings.OPENAI_API_KEY)

namespace = f"llamaindex_test_{int(time.time())}"
print(f"Test namespace: {namespace}\n")

# Create test document
test_doc = Document(text="CSR test document with sustainability and environmental focus")

try:
    # Method 1: Original approach
    print("Method 1: Using PineconeVectorStore directly...")
    vector_store = PineconeVectorStore(
        pinecone_index=pinecone_index,
        namespace=namespace
    )

    # Create storage context
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Build index
    vector_index = VectorStoreIndex.from_documents(
        [test_doc],
        storage_context=storage_context
    )
    print("✓ Index built\n")

    # Wait
    print("Waiting 5 seconds for propagation...")
    time.sleep(5)

    # Check Pinecone stats
    print("\n=== Checking Pinecone Stats ===")
    stats = pinecone_index.describe_index_stats()
    print(f"Total vectors: {stats.get('total_vector_count', 0)}")

    namespaces = stats.get('namespaces', {})
    if namespace in namespaces:
        print(f"✓ SUCCESS! Namespace '{namespace}' found!")
        print(f"  Vectors: {namespaces[namespace].get('vector_count', 0)}")
    else:
        print(f"✗ Namespace '{namespace}' NOT found in stats")
        print(f"  Available namespaces: {list(namespaces.keys())[:5]}")

        # Try direct query to see if vectors exist but stats aren't updated
        print("\n=== Testing Direct Query to Namespace ===")
        test_embedding = Settings.embed_model.get_text_embedding("test query")
        query_result = pinecone_index.query(
            vector=test_embedding,
            top_k=1,
            namespace=namespace,
            include_metadata=True
        )
        if query_result.get('matches'):
            print(f"✓ Vectors exist in namespace (found {len(query_result['matches'])} matches)")
            print("  Stats may be delayed - vectors are uploaded correctly!")
        else:
            print("✗ No vectors found in namespace")

except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
