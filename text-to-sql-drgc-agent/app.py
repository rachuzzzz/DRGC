"""Streamlit web interface for the Text-to-SQL agent."""

import streamlit as st
import pandas as pd
from pathlib import Path
from loguru import logger

from graph import run_agent
from tools import seed_examples, semantic_cache, few_shot_retriever
from core.database import get_db_manager
from core.data_loader import DataLoader

SPIDER_DB_DIR = Path("./data/spider/spider_data/database")

def get_spider_databases():
    """Return sorted list of available Spider database names."""
    if SPIDER_DB_DIR.exists():
        return sorted([d.name for d in SPIDER_DB_DIR.iterdir() if d.is_dir()])
    return []

# Page configuration
st.set_page_config(
    page_title="Text-to-SQL Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title
st.title("🔍 Text-to-SQL Agent")
st.markdown("**State-of-the-Art Multi-Agent Architecture for Complex Database Queries**")
st.markdown("---")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    # Spider database selector
    st.subheader("Spider Database")
    spider_dbs = get_spider_databases()

    if spider_dbs:
        selected_db = st.selectbox(
            "Select database:",
            options=spider_dbs,
            index=spider_dbs.index("concert_singer") if "concert_singer" in spider_dbs else 0
        )
        st.session_state["selected_db_id"] = selected_db
    else:
        st.warning("No Spider databases found.")
        st.session_state["selected_db_id"] = None

    # Show tables for selected DB
    db_id = st.session_state.get("selected_db_id")
    if db_id:
        db_uri = f"sqlite:///./data/spider/spider_data/database/{db_id}/{db_id}.sqlite"
        current_db = get_db_manager(db_uri)
        tables = current_db.get_all_table_names()
        st.info(f"{len(tables)} tables")
        with st.expander("View Tables"):
            for table in tables:
                st.text(f"• {table}")
    
    st.markdown("---")
    
    # Agent settings
    st.subheader("Agent Settings")
    
    show_plan = st.checkbox("Show Query Plan", value=True)
    show_schema = st.checkbox("Show Selected Schema", value=False)
    show_iterations = st.checkbox("Show Correction Iterations", value=True)
    
    st.markdown("---")
    
    # Tools
    st.subheader("Tools")
    
    if st.button("🌱 Seed Examples"):
        with st.spinner("Seeding example queries..."):
            seed_examples()
        st.success("Examples seeded!")
    
    if st.button("🗑️ Clear Cache"):
        semantic_cache.clear()
        st.success("Cache cleared!")
    
    if st.button("📚 Add Custom Example"):
        st.session_state['show_example_form'] = True
    
    
    st.markdown("---")
    
    # Stats
    st.subheader("📊 Stats")
    if 'query_count' not in st.session_state:
        st.session_state['query_count'] = 0
    st.metric("Queries Run", st.session_state['query_count'])

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 Ask Your Question")
    
    # Example questions
    st.markdown("**Example Questions:**")
    examples = [
        "What is the total revenue by product category?",
        "Show me the top 5 customers by purchase amount",
        "Calculate the month-over-month growth in sales",
        "Which products have never been ordered?"
    ]
    
    example_cols = st.columns(2)
    for i, example in enumerate(examples):
        with example_cols[i % 2]:
            if st.button(example, key=f"ex_{i}"):
                st.session_state['question'] = example
    
    # Question input
    question = st.text_area(
        "Enter your question:",
        value=st.session_state.get('question', ''),
        height=100,
        key='question_input'
    )
    
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 3])
    
    with col_btn1:
        submit = st.button("🚀 Run Query", type="primary", use_container_width=True)
    
    with col_btn2:
        clear = st.button("🔄 Clear", use_container_width=True)
        if clear:
            st.session_state['question'] = ''
            st.rerun()

with col2:
    st.subheader("ℹ️ About")
    st.markdown("""
    This agent uses a multi-stage DRGC pipeline:
    
    1. **📋 Planner**: Decomposes the question
    2. **🔍 Schema Linker**: Finds relevant tables
    3. **⚙️ Generator**: Writes SQL with CoT
    4. **✅ Critic**: Validates and self-corrects
    
    **Features:**
    - Semantic caching
    - Dynamic few-shot learning
    - Execution-guided error correction
    - Support for complex nested queries
    """)

# Process query
if submit and question:
    st.session_state['query_count'] += 1
    
    with st.spinner("🤖 Agent is working..."):
        try:
            # Run the agent with selected Spider database
            result = run_agent(question, db_id=st.session_state.get("selected_db_id"))
            
            # Display results
            st.markdown("---")
            st.subheader("📊 Results")
            
            # Success/Error indicator
            if result.get('error'):
                st.error(f"❌ **Error**: {result['error']}")
            else:
                st.success("✅ **Query Successful**")
            
            # Tabs for different views
            tab1, tab2, tab3, tab4 = st.tabs(["SQL Query", "Results", "Execution Details", "Agent Trace"])
            
            with tab1:
                st.markdown("**Generated SQL:**")
                sql = result.get('sql_query', 'N/A')
                st.code(sql, language='sql')
                
                # Copy button (simulated)
                if sql != 'N/A':
                    st.download_button(
                        label="📋 Copy SQL",
                        data=sql,
                        file_name="query.sql",
                        mime="text/plain"
                    )
            
            with tab2:
                if result.get('error'):
                    st.error(result['error'])
                else:
                    result_preview = result.get('result_preview', 'No results')
                    st.text(result_preview)
                    
                    # Try to display as dataframe
                    query_result = result.get('query_result')
                    if query_result and isinstance(query_result, list) and len(query_result) > 0:
                        try:
                            if hasattr(query_result[0], '_mapping'):
                                df = pd.DataFrame([dict(row._mapping) for row in query_result])
                            else:
                                df = pd.DataFrame(query_result)
                            st.dataframe(df, use_container_width=True)
                        except Exception:
                            pass
            
            with tab3:
                metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
                
                with metrics_col1:
                    exec_time = result.get('execution_time_ms', 0)
                    st.metric("Execution Time", f"{exec_time:.2f}ms" if exec_time else "N/A")
                
                with metrics_col2:
                    total_time = result.get('total_latency_ms', 0)
                    st.metric("Total Latency", f"{total_time:.2f}ms" if total_time else "N/A")
                
                with metrics_col3:
                    iterations = result.get('iterations', 0)
                    st.metric("Correction Iterations", iterations)
                
                st.markdown("---")
                
                # Cache hit
                if result.get('cache_hit'):
                    st.info("⚡ **Cache Hit** - Result retrieved from semantic cache")
                
                # Selected tables
                if show_schema and result.get('relevant_tables'):
                    st.markdown("**Selected Tables:**")
                    st.write(", ".join(result['relevant_tables']))
            
            with tab4:
                if show_plan and result.get('plan'):
                    st.markdown("**📋 Logical Plan:**")
                    st.text(result['plan'])
                    st.markdown("---")
                
                if show_iterations and result.get('iterations', 0) > 0:
                    st.markdown(f"**🔄 Self-Correction:** {result['iterations']} iteration(s)")
                    if result.get('error_type'):
                        st.text(f"Error Type: {result['error_type']}")
                
                if result.get('few_shot_examples'):
                    st.markdown("**📚 Retrieved Examples:**")
                    st.text(f"Used {len(result['few_shot_examples'])} similar examples")
        
        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
            logger.error(f"Streamlit error: {e}")

# Custom example form
if st.session_state.get('show_example_form', False):
    st.markdown("---")
    st.subheader("➕ Add Custom Example")
    
    with st.form("example_form"):
        ex_question = st.text_input("Question")
        ex_sql = st.text_area("SQL", height=150)
        ex_complexity = st.selectbox("Complexity", ["simple", "medium", "complex"])
        
        col1, col2 = st.columns([1, 4])
        with col1:
            submit_ex = st.form_submit_button("Add")
        with col2:
            cancel_ex = st.form_submit_button("Cancel")
        
        if submit_ex and ex_question and ex_sql:
            few_shot_retriever.add_example(
                question=ex_question,
                sql=ex_sql,
                complexity=ex_complexity
            )
            st.success("Example added!")
            st.session_state['show_example_form'] = False
            st.rerun()
        
        if cancel_ex:
            st.session_state['show_example_form'] = False
            st.rerun()

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: gray;'><small>Multi-Agent Text-to-SQL System powered by LangGraph & Ollama</small></div>", unsafe_allow_html=True)
