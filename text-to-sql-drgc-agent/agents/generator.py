"""
SQL Generator Agent: Translates logical plans into SQL queries.
"""

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from loguru import logger
from core.state import AgentState
from config import settings


class SQLGeneratorAgent:
    """
    Translates logical plans into valid SQL queries using Chain-of-Thought reasoning.
    """

    def __init__(self):
        self.llm = ChatOllama(
            model=settings.ollama_model_sql,
            temperature=settings.ollama_temperature,
            base_url=settings.ollama_base_url
        )

        self.system_prompt = """You are an expert SQL engineer. Write correct, efficient SQL queries.

CRITICAL RULES:
1. Use ONLY the provided schema - Never hallucinate table or column names
2. Follow the logical plan exactly - Each plan step should map to SQL logic
3. Think before coding - Explain your approach first (Chain-of-Thought)
4. Be dialect-aware - Adjust syntax for the target database
5. Return ONLY the SQL - No markdown formatting, no extra text

Chain-of-Thought Process:
Before writing SQL, briefly explain:
- What tables will you join and how?
- What filters will you apply?
- What aggregations are needed?
- What is the logical flow?

Then write the SQL with inline comments.

SCHEMA:
{schema_context}

LOGICAL PLAN:
{plan}

USER QUESTION:
{question}

Now think through the solution, then write the SQL:"""

        self.generation_prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_prompt),
            ("user", "Generate the SQL query:")
        ])

    def generate(self, state: AgentState, few_shot_examples=None) -> dict:
        """Generate SQL query from plan and schema."""
        logger.info("SQL GENERATOR: Creating SQL query from plan")

        question = state["question"]
        plan = state.get("plan", "")
        schema_context = state.get("schema_context", "")

        if not schema_context:
            logger.error("No schema context available")
            return {
                "error": "Cannot generate SQL without schema context",
                "should_retry": False
            }

        try:
            if few_shot_examples and settings.enable_dynamic_few_shot:
                examples = [
                    {"question": ex.get("question", ""), "sql": ex.get("sql", "")}
                    for ex in few_shot_examples
                ]

                example_prompt = ChatPromptTemplate.from_messages([
                    ("human", "{question}"),
                    ("ai", "{sql}")
                ])

                few_shot_prompt = FewShotChatMessagePromptTemplate(
                    example_prompt=example_prompt,
                    examples=examples
                )

                full_prompt = ChatPromptTemplate.from_messages([
                    ("system", self.system_prompt),
                    few_shot_prompt,
                    ("user", "Generate the SQL query:")
                ])

                chain = full_prompt | self.llm
            else:
                chain = self.generation_prompt | self.llm

            response = chain.invoke({
                "question": question,
                "plan": plan,
                "schema_context": schema_context
            })

            sql = self._clean_sql(response.content)

            logger.info(f"Generated SQL ({len(sql)} characters)")
            logger.debug(f"SQL: {sql}")

            return {
                "sql_query": sql,
                "sql_explanation": response.content
            }

        except Exception as e:
            logger.error(f"SQL generation error: {e}")
            return {
                "error": f"SQL generation failed: {str(e)}",
                "should_retry": False
            }

    def _clean_sql(self, raw_sql: str) -> str:
        """Clean SQL output from LLM response."""
        sql = raw_sql.replace("```sql", "").replace("```", "").strip()

        lines = sql.split("\n")
        sql_start_idx = None

        for i, line in enumerate(lines):
            if any(keyword in line.upper() for keyword in ["SELECT", "WITH", "INSERT", "UPDATE", "DELETE"]):
                sql_start_idx = i
                break

        if sql_start_idx is not None:
            sql = "\n".join(lines[sql_start_idx:])

        return sql.strip()


def generator_node(state: AgentState) -> dict:
    """LangGraph node wrapper for SQLGeneratorAgent."""
    agent = SQLGeneratorAgent()
    few_shot = state.get("few_shot_examples", None)
    return agent.generate(state, few_shot_examples=few_shot)
