#!/usr/bin/env python
"""Quick test script to process test.csv"""

import pandas as pd
from backend import Company, process_companies

# Read test CSV
df = pd.read_csv("test.csv")
print("CSV loaded successfully")
print(f"Columns: {df.columns.tolist()}")
print(f"\nData:\n{df}")

# Extract company
companies = [
    Company(name=row["Company Name"], website=row["Website"])
    for _, row in df.iterrows()
    if pd.notna(row["Company Name"]) and pd.notna(row["Website"])
]

print(f"\n{len(companies)} companies found:")
for c in companies:
    print(f"  - {c.name}: {c.website}")

# Process (this will test the full pipeline)
print("\nStarting processing...")

def progress_callback(company_name, stage):
    print(f"  [{company_name}] {stage}")

try:
    results = process_companies(companies, progress_callback=progress_callback)

    print("\n=== RESULTS ===")
    for result in results:
        print(f"\nCompany: {result.company.name}")
        print(f"Status: {result.status}")
        print(f"Source: {result.search_result.source_type}")
        if result.status == "Success":
            print(f"CSR Budget: {result.csr_data.csr_budget}")
            print(f"Focus Areas: {result.csr_data.focus_areas}")
            print(f"Committee Members: {result.csr_data.committee_members}")
            print(f"Implementation Partners: {result.csr_data.implementation_partners}")
        else:
            print(f"Error: {result.error_message}")
        print(f"Processing time: {result.processing_time:.2f}s")

except Exception as e:
    print(f"\nERROR: {e}")
    import traceback
    traceback.print_exc()
