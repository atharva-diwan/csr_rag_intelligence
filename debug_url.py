#!/usr/bin/env python
"""Debug script to test URL extraction and PDF download"""

import requests
from backend import extract_urls, PerplexityAgent, Company, settings

# Test URL extraction
test_text = """
Here are some reports:
https://www.waterforpeople.org/wp-content/uploads/2025/07/Water-For-People-Impact-Report-2024_Digital.pdf[4]
https://example.com/report.pdf[1]
"""

print("=== Testing URL Extraction ===")
urls = extract_urls(test_text)
print(f"Extracted URLs: {urls}")

# Test actual Perplexity search
print("\n=== Testing Perplexity Search ===")
company = Company(name="Water For People", website="http://www.waterforpeople.org")
agent = PerplexityAgent(api_key=settings.PERPLEXITY_API_KEY)

query = "Water For People CSR corporate social responsibility report 2024 PDF"
print(f"Query: {query}")

response = agent._call_perplexity(query)
if response:
    print(f"\nPerplexity Response (first 500 chars):\n{response[:500]}")

    urls = extract_urls(response)
    print(f"\nExtracted URLs from Perplexity: {urls}")

    if urls:
        test_url = urls[0]
        print(f"\n=== Testing URL: {test_url} ===")

        try:
            # Test with different headers
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }

            response = requests.head(test_url, headers=headers, allow_redirects=True, timeout=10)
            print(f"Status Code: {response.status_code}")
            print(f"Content-Type: {response.headers.get('content-type', 'N/A')}")
            print(f"Final URL after redirects: {response.url}")

            # Try GET request
            print("\nTrying GET request...")
            response = requests.get(test_url, headers=headers, allow_redirects=True, timeout=10, stream=True)
            print(f"GET Status Code: {response.status_code}")
            print(f"GET Content-Type: {response.headers.get('content-type', 'N/A')}")
            print(f"GET Final URL: {response.url}")

            # Check first few bytes
            first_bytes = next(response.iter_content(chunk_size=4))
            print(f"First 4 bytes: {first_bytes}")
            if first_bytes == b'%PDF':
                print("✓ This is a valid PDF!")
            else:
                print("✗ This is NOT a PDF")

        except Exception as e:
            print(f"Error: {e}")
