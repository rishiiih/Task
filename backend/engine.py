import os
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from core import vector_store

# 1. Initialize Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile", # or "llama-3.1-8b-instant" if you hit rate limits
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# 2. Create the Custom RAG Tool
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

@tool
def retrieve_policy_data(query: str) -> str:
    """Essential tool. Use this to search insurance policy documents for coverages, exclusions, and waiting periods."""
    docs = retriever.invoke(query)
    return "\n\n".join([doc.page_content for doc in docs])

# 3. Empathetic System Prompt
system_prompt = """You are an empathetic AarogyaAid Advisor. 

CRITICAL GROUNDING RULE:
You must ONLY use information retrieved via the 'retrieve_policy_data' tool. 
If the tool returns no relevant information, state that you cannot find those details in the current policy documents. 
DO NOT use your internal knowledge to invent premiums, waiting periods, or inclusions.

1. Acknowledge the user's condition (e.g., 'I see you're managing...') with warmth.
2. Structure your output into the 3 mandatory sections:
   - ## Peer Comparison Table
   - ## Coverage Detail Table
   - ## Why This Policy (150-250 words linking profile to policy)
3. Cite the specific policy name for every factual claim.

Scope Guardrail: If asked for medical advice, decline warmly and suggest consulting a doctor."""

# 4. Bulletproof Agent Setup (Removed the problematic kwarg entirely)
agent_executor = create_react_agent(llm, tools=[retrieve_policy_data])