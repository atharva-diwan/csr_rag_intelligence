#!/usr/bin/env python
"""Wait for Pinecone stats to update"""

from backend import settings
from pinecone import Pinecone
import time

print("=== Waiting for Pinecone Stats Update ===\n")

pc = Pinecone(api_key=settings.PINECONE_API_KEY)
index = pc.Index(settings.PINECONE_INDEX_NAME)

print("Checking stats every 5 seconds...\n")

for i in range(12):  # Check for 1 minute total
    stats = index.describe_index_stats()
    total_vectors = stats.get('total_vector_count', 0)
    namespaces = list(stats.get('namespaces', {}).keys())

    print(f"[{i*5}s] Total vectors: {total_vectors}, Namespaces: {len(namespaces)}")

    if namespaces:
        print(f"  Namespaces found: {namespaces[:5]}")  # Show first 5
        for ns in namespaces[:3]:
            count = stats['namespaces'][ns].get('vector_count', 0)
            print(f"    - {ns}: {count} vectors")

    if total_vectors > 0:
        print(f"\n✓ Success! Found {total_vectors} total vectors")
        break

    if i < 11:
        time.sleep(5)

print("\n=== Final Check ===")
if total_vectors == 0:
    print("⚠ Stats still show 0 vectors after 1 minute")
    print("\nPossible reasons:")
    print("1. Pinecone stats API has significant delay (can take several minutes)")
    print("2. Vectors might be in default namespace instead of named namespaces")
    print("3. Check Pinecone web console: https://app.pinecone.io/")
else:
    print(f"✓ Found {total_vectors} vectors in {len(namespaces)} namespace(s)")
