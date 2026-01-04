"""
CSR Research RAG Application - Streamlit Frontend
User interface for uploading CSV files and viewing CSR extraction results
"""

import streamlit as st
import pandas as pd
import time
from typing import Dict, Any

# Import backend functions
from backend import Company, process_companies, ProcessingResult


# ==================== PAGE CONFIGURATION ====================

st.set_page_config(
    page_title="CSR Research Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== STYLING ====================

st.markdown("""
    <style>
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
    .success-box {
        padding: 10px;
        border-radius: 5px;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .error-box {
        padding: 10px;
        border-radius: 5px;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
    </style>
    """, unsafe_allow_html=True)


# ==================== HELPER FUNCTIONS ====================

def create_export_dataframe(results: list) -> pd.DataFrame:
    """Convert processing results to exportable DataFrame"""
    export_data = []

    for result in results:
        # Format document sources
        if result.search_result.documents:
            doc_types = [doc.document_type for doc in result.search_result.documents]
            doc_urls = [doc.url for doc in result.search_result.documents]
            source_summary = f"{len(result.search_result.documents)} documents: " + ", ".join(doc_types)
            report_urls = "; ".join(doc_urls)
        else:
            source_summary = "Web Generated" if result.search_result.search_content else "No sources"
            report_urls = "N/A"

        export_data.append({
            "Company Name": result.company.name,
            "Website": result.company.website,
            "Status": result.status,
            "Sources": source_summary,
            "Report URLs": report_urls,
            "CSR Budget": result.csr_data.csr_budget,
            "Focus Areas": ", ".join(result.csr_data.focus_areas) if result.csr_data.focus_areas else "Not Available",
            "Committee Members": ", ".join(result.csr_data.committee_members) if result.csr_data.committee_members else "Not Available",
            "Implementation Partners": ", ".join(result.csr_data.implementation_partners) if result.csr_data.implementation_partners else "Not Available",
            "Processing Time (s)": f"{result.processing_time:.2f}",
            "Error Message": result.error_message or ""
        })

    return pd.DataFrame(export_data)


def display_result_card(result: ProcessingResult):
    """Display individual company result in an expander"""

    # Status icon
    status_icon = "✓" if result.status == "Success" else "✗"

    with st.expander(f"{status_icon} {result.company.name} - {result.status}", expanded=False):
        col1, col2 = st.columns([1, 3])

        with col1:
            # Status badge
            if result.status == "Success":
                st.markdown('<div class="success-box">Success</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="error-box">Failed</div>', unsafe_allow_html=True)
                if result.error_message:
                    st.error(f"Error: {result.error_message}")

            # Source information - display all documents
            if result.search_result.documents:
                st.info(f"**Sources:** {len(result.search_result.documents)} document(s)")
                for idx, doc in enumerate(result.search_result.documents, 1):
                    st.markdown(f"**{idx}. {doc.document_type}**")
                    st.markdown(f"[View Report]({doc.url})")
            elif result.search_result.search_content:
                st.info("**Source:** Web Generated")
            else:
                st.warning("**Source:** Not Available")

            st.caption(f"Processing time: {result.processing_time:.2f}s")

        with col2:
            if result.csr_data and result.status == "Success":
                # CSR Budget
                st.markdown("**💰 CSR Budget:**")
                st.write(result.csr_data.csr_budget)

                # Focus Areas
                st.markdown("**🎯 Focus Areas:**")
                if result.csr_data.focus_areas:
                    for area in result.csr_data.focus_areas:
                        st.write(f"• {area}")
                else:
                    st.write("Not Available")

                # Committee Members
                st.markdown("**👥 Committee Members:**")
                if result.csr_data.committee_members:
                    for member in result.csr_data.committee_members:
                        st.write(f"• {member}")
                else:
                    st.write("Not Available")

                # Implementation Partners
                st.markdown("**🤝 Implementation Partners:**")
                if result.csr_data.implementation_partners:
                    for partner in result.csr_data.implementation_partners:
                        st.write(f"• {partner}")
                else:
                    st.write("Not Available")


# ==================== SESSION STATE ====================

if "results" not in st.session_state:
    st.session_state.results = None

if "processing" not in st.session_state:
    st.session_state.processing = False


# ==================== MAIN APP ====================

# Header
st.title("📊 CSR Research Intelligence Platform")
st.markdown("""
Upload a CSV file with company data to automatically find and analyze their CSR reports.
The system will search for official reports (2024-2025) and extract key CSR information.
""")

# Sidebar
with st.sidebar:
    st.header("About")
    st.info("""
    This application uses:
    - **Perplexity API** for intelligent report search
    - **LlamaIndex** for RAG orchestration
    - **Pinecone** for vector storage
    - **GPT-5-mini** for data extraction
    """)

    st.header("Required CSV Format")
    st.code("""
Company Name,Website
Apple Inc.,https://apple.com
Microsoft Corp.,https://microsoft.com
    """)

    st.header("Extracted Fields")
    st.markdown("""
    - CSR Budget
    - Focus Areas
    - Committee Members
    - Implementation Partners
    """)

# Main content area
st.header("1. Upload Company Data")

uploaded_file = st.file_uploader(
    "Upload CSV file with 'Company Name' and 'Website' columns",
    type=['csv'],
    help="The CSV must contain at least two columns: 'Company Name' and 'Website'"
)

if uploaded_file:
    try:
        # Read and validate CSV
        df = pd.read_csv(uploaded_file)

        # Validate columns
        if "Company Name" not in df.columns or "Website" not in df.columns:
            st.error("❌ CSV must contain 'Company Name' and 'Website' columns")
            st.stop()

        # Preview data
        st.success(f"✓ Found {len(df)} companies in the CSV")

        st.subheader("Preview")
        st.dataframe(df.head(10), width='stretch')

        # Extract companies
        companies = [
            Company(name=row["Company Name"], website=row["Website"])
            for _, row in df.iterrows()
            if pd.notna(row["Company Name"]) and pd.notna(row["Website"])
        ]

        st.info(f"📋 {len(companies)} valid companies ready for processing")

        # ==================== PROCESSING ====================

        st.header("2. Process Companies")

        col1, col2, col3 = st.columns([1, 1, 2])

        with col1:
            process_button = st.button(
                "🚀 Start Processing",
                type="primary",
                disabled=st.session_state.processing,
                width='stretch'
            )

        with col2:
            if st.session_state.results:
                if st.button("🔄 Reset", width='stretch'):
                    st.session_state.results = None
                    st.rerun()

        if process_button:
            st.session_state.processing = True
            st.session_state.results = []

            # Progress tracking
            progress_bar = st.progress(0)
            status_container = st.empty()
            detail_container = st.empty()
            results_container = st.container()

            # Progress callback with detailed status
            def progress_callback(company_name: str, stage: str):
                # Update detailed status with user-friendly messages
                detail_container.info(f"📄 {stage}")

            # Process each company
            for i, company in enumerate(companies):
                status_container.success(f"⏳ **Processing {i+1}/{len(companies)}: {company.name}**")

                try:
                    # Process single company
                    result = process_companies([company], progress_callback=progress_callback)[0]
                    st.session_state.results.append(result)

                    # Update progress
                    progress_bar.progress((i + 1) / len(companies))

                    # Clear detail status
                    detail_container.success(f"✅ Completed {company.name}")

                    # Display result
                    with results_container:
                        display_result_card(result)

                except Exception as e:
                    detail_container.error(f"❌ Error: {str(e)}")
                    st.error(f"Error processing {company.name}: {e}")

            # Complete
            status_container.success("✅ Processing complete!")
            st.session_state.processing = False

        # ==================== RESULTS DISPLAY ====================

        if st.session_state.results:
            st.header("3. Results")

            # Summary metrics
            total = len(st.session_state.results)
            successful = len([r for r in st.session_state.results if r.status == "Success"])
            failed = total - successful

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Companies", total)
            with col2:
                st.metric("Successful", successful)
            with col3:
                st.metric("Failed", failed)
            with col4:
                success_rate = (successful / total * 100) if total > 0 else 0
                st.metric("Success Rate", f"{success_rate:.1f}%")

            # Results display
            st.subheader("Detailed Results")

            # Display all results
            for result in st.session_state.results:
                display_result_card(result)

            # Export functionality
            st.subheader("Export Results")

            export_df = create_export_dataframe(st.session_state.results)

            col1, col2 = st.columns([1, 3])

            with col1:
                csv = export_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name=f"csr_results_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    width='stretch'
                )

            # Preview export data
            with st.expander("Preview Export Data"):
                st.dataframe(export_df, width='stretch')

    except Exception as e:
        st.error(f"❌ Error processing file: {e}")

else:
    # Instructions when no file is uploaded
    st.info("""
    👆 Upload a CSV file to get started.

    **How it works:**
    1. Upload a CSV with company names and websites
    2. Click "Start Processing" to begin analysis
    3. The system will:
       - Search for official CSR/Annual/Sustainability reports (2024-2025)
       - Download and analyze the reports
       - Extract key CSR information
       - Display results with source attribution
    4. Download the results as a CSV file
    """)

# Footer
st.markdown("---")
st.caption("CSR Research Intelligence Platform | Powered by Perplexity, LlamaIndex, Pinecone, and GPT-5-mini")
