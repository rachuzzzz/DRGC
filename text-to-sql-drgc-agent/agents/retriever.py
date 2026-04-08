"""
Schema Linker Agent (Selector): Identifies relevant tables and columns.
"""

from typing import List
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from loguru import logger
from core.state import AgentState
from core.database import get_db_manager
from config import settings


class SchemaLinkerAgent:
    """
    Performs schema pruning to reduce context noise.
    Identifies only the relevant tables and columns needed for the query.
    """

    def __init__(self):
        # Use fast model for schema selection
        self.llm = ChatOllama(
            model=settings.ollama_model_fast,
            temperature=0,
            base_url=settings.ollama_base_url
        )

        self.table_selection_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a database schema expert. Identify which tables are relevant for the user's question.

Instructions:
1. Analyze the question and logical plan
2. Select ONLY tables that are strictly necessary
3. Be conservative - include a table only if clearly needed
4. Return ONLY a comma-separated list of table names (no explanations)

Example:
Question: "What is the average order value by customer segment?"
Available Tables: customers, orders, products, invoices, shipments, employees
Response: customers, orders"""),
            ("user", """Question: {question}

Plan: {plan}

Available Tables: {all_tables}

Return comma-separated table names:""")
        ])

    def select_tables(self, question: str, plan: str, all_tables: List[str]) -> List[str]:
        """Select relevant tables using LLM reasoning."""
        try:
            chain = self.table_selection_prompt | self.llm
            response = chain.invoke({
                "question": question,
                "plan": plan,
                "all_tables": ", ".join(all_tables)
            })

            selected = [t.strip() for t in response.content.split(",")]
            selected = [t for t in selected if t in all_tables]

            logger.info(f"Selected {len(selected)} tables from {len(all_tables)} available")
            return selected if selected else all_tables[:5]

        except Exception as e:
            logger.error(f"Table selection error: {e}")
            return all_tables[:5]

    def retrieve_schema(self, state: AgentState) -> dict:
        """Retrieve and prune schema information to only relevant tables."""
        logger.info("SCHEMA LINKER: Retrieving relevant tables and schema")

        question = state["question"]
        plan = state.get("plan", "")

        try:
            db = get_db_manager(state.get("database_uri"))
            all_tables = db.get_all_table_names()
            logger.info(f"Database has {len(all_tables)} tables")

            if plan:
                selected_tables = self.select_tables(question, plan, all_tables)
            else:
                selected_tables = all_tables[:10]

            schema_context = db.get_schema_for_tables(selected_tables)

            schema_metadata = {}
            for table in selected_tables:
                metadata = db.get_table_metadata(table)
                schema_metadata[table] = metadata

            logger.info(f"Selected {len(selected_tables)} tables: {', '.join(selected_tables)}")

            return {
                "relevant_tables": selected_tables,
                "schema_context": schema_context,
                "schema_metadata": schema_metadata
            }

        except Exception as e:
            logger.error(f"Schema retrieval error: {e}")
            return {
                "error": f"Schema retrieval failed: {str(e)}",
                "should_retry": False
            }


def schema_linker_node(state: AgentState) -> dict:
    """LangGraph node wrapper for SchemaLinkerAgent."""
    agent = SchemaLinkerAgent()
    return agent.retrieve_schema(state)
