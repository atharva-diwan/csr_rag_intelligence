#!/usr/bin/env python
"""Test to verify embedding dimensions"""

from backend import settings
from openai import OpenAI

print("=== Testing Embedding Dimensions ===\n")

client = OpenAI(api_key=settings.OPENAI_API_KEY)

# Create a test embedding
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="test text"
)

embedding = response.data[0].embedding
dimension = len(embedding)

print(f"Model: text-embedding-3-small")
print(f"Embedding dimension: {dimension}")
print(f"\nPinecone index dimension: 1024")
print(f"Match: {'✓ YES' if dimension == 1024 else '✗ NO - MISMATCH!'}")

if dimension != 1024:
    print(f"\n⚠ DIMENSION MISMATCH DETECTED!")
    print(f"  Expected (Pinecone): 1024")
    print(f"  Actual (OpenAI): {dimension}")
    print(f"\n  This will cause vector uploads to FAIL silently.")
    print(f"\n  SOLUTION: Recreate Pinecone index with dimension={dimension}")
