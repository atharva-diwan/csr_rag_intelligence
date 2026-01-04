#!/usr/bin/env python
"""Test PDF download with a known URL"""

import requests
from backend import PDFHandler, sanitize_company_name

# Test with the actual PDF URL (cleaned)
test_url = "https://www.waterforpeople.org/wp-content/uploads/2025/07/Water-For-People-Impact-Report-2024_Digital.pdf"

print(f"Testing PDF download from: {test_url}\n")

# Test if URL is accessible
try:
    headers = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }

    print("1. Testing HEAD request...")
    response = requests.head(test_url, headers=headers, allow_redirects=True, timeout=10)
    print(f"   Status: {response.status_code}")
    print(f"   Content-Type: {response.headers.get('content-type', 'N/A')}")
    print(f"   Final URL: {response.url}")

    print("\n2. Testing GET request...")
    response = requests.get(test_url, headers=headers, allow_redirects=True, timeout=10, stream=True)
    print(f"   Status: {response.status_code}")
    print(f"   Content-Type: {response.headers.get('content-type', 'N/A')}")

    # Check if it's a PDF
    first_chunk = next(response.iter_content(chunk_size=4))
    print(f"   First 4 bytes: {first_chunk}")

    if first_chunk == b'%PDF':
        print("   ✓ This is a valid PDF!")

        print("\n3. Testing PDFHandler download...")
        pdf_handler = PDFHandler()
        try:
            pdf_path = pdf_handler.download_pdf(test_url, "Water For People")
            print(f"   ✓ Successfully downloaded to: {pdf_path}")

            print("\n4. Testing PDF parsing...")
            documents = pdf_handler.parse_pdf_with_llamaindex(pdf_path)
            print(f"   ✓ Successfully parsed {len(documents)} pages")
            print(f"   Total text length: {sum(len(doc.text) for doc in documents)} characters")
            print(f"\n   First 200 chars:\n   {documents[0].text[:200] if documents else 'No text'}")

        except Exception as e:
            print(f"   ✗ Error: {e}")
    else:
        print(f"   ✗ This is NOT a PDF - first bytes: {first_chunk}")
        # Try to read some content to see what it is
        content = first_chunk + response.content[:500]
        print(f"\n   Content preview:\n   {content.decode('utf-8', errors='ignore')[:300]}")

except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
