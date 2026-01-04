#!/usr/bin/env python
"""Check Pinecone configuration and list namespaces"""

from backend import settings
from pinecone import Pinecone
import os

print("=== Pinecone Configuration Check ===\n")

# Check environment variables
print("Environment Variables:")
print(f"  PINECONE_API_KEY: {settings.PINECONE_API_KEY[:20]}... (hidden)")
print(f"  PINECONE_INDEX_NAME: {settings.PINECONE_INDEX_NAME}")
print(f"  PINECONE_ENVIRONMENT: {settings.PINECONE_ENVIRONMENT}")

# Initialize Pinecone
print("\n=== Connecting to Pinecone ===")
try:
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    print("✓ Successfully connected to Pinecone")

    # List all indexes
    print("\n=== Available Indexes ===")
    indexes = pc.list_indexes()
    print(f"Found {len(indexes)} index(es):")
    for idx in indexes:
        print(f"  - {idx['name']}")

    # Check if our index exists
    print(f"\n=== Checking Index: {settings.PINECONE_INDEX_NAME} ===")
    index_exists = any(idx['name'] == settings.PINECONE_INDEX_NAME for idx in indexes)

    if index_exists:
        print(f"✓ Index '{settings.PINECONE_INDEX_NAME}' exists")

        # Connect to the index
        index = pc.Index(settings.PINECONE_INDEX_NAME)

        # Get index stats
        print("\n=== Index Statistics ===")
        stats = index.describe_index_stats()
        print(f"Stats: {stats}")

        # Check namespaces
        print("\n=== Namespaces ===")
        if 'namespaces' in stats:
            namespaces = stats['namespaces']
            if namespaces:
                print(f"Found {len(namespaces)} namespace(s):")
                for ns_name, ns_stats in namespaces.items():
                    print(f"  - {ns_name}: {ns_stats.get('vector_count', 0)} vectors")
            else:
                print("⚠ No namespaces found in index")
                print("\nThis could mean:")
                print("  1. No data has been uploaded yet")
                print("  2. The index was recently created")
                print("  3. Vectors were uploaded without namespaces")
        else:
            print("⚠ 'namespaces' key not found in stats")
            print(f"Available keys: {list(stats.keys())}")

        # Try to list vectors (if supported)
        print("\n=== Testing Vector Operations ===")
        try:
            # Try querying with a dummy vector
            test_vector = [0.1] * 1536  # text-embedding-3-small dimension
            result = index.query(
                vector=test_vector,
                top_k=1,
                include_metadata=True
            )
            print(f"✓ Query successful. Matches: {len(result.get('matches', []))}")
            if result.get('matches'):
                print(f"  First match namespace: {result['matches'][0].get('namespace', 'default')}")
        except Exception as e:
            print(f"⚠ Query test failed: {e}")

    else:
        print(f"✗ Index '{settings.PINECONE_INDEX_NAME}' does NOT exist")
        print("\nYou need to create the index first:")
        print(f"  1. Go to https://app.pinecone.io/")
        print(f"  2. Create a new index named: {settings.PINECONE_INDEX_NAME}")
        print(f"  3. Set dimensions: 1536")
        print(f"  4. Set metric: cosine")

except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()

print("\n=== Check Complete ===")
