import os
from langchain.agents import AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent
from langchain import hub
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain_core.tools import tool
from supabase.client import Client, create_client

# Global variables for the agent components
_agent_executor = None
_vector_store = None
_llm = None

def _initialize_components():
    """Initialize the LangChain components if not already done"""
    global _agent_executor, _vector_store, _llm
    
    if _agent_executor is not None:
        return
    
    # Load environment variables
    supabase_url = os.environ.get("SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
    
    if not supabase_url or not supabase_key:
        raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in environment variables")
    
    # Initialize Supabase client
    supabase: Client = create_client(supabase_url, supabase_key)
    
    # Initialize embeddings model
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # Initialize vector store
    _vector_store = SupabaseVectorStore(
        embedding=embeddings,
        client=supabase,
        table_name="documents_vectors",  # Use separate table for vectors
        query_name="match_documents",
    )
    
    # Initialize LLM
    _llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # Pull prompt from hub
    prompt = hub.pull("hwchase17/openai-functions-agent")
    
    # Create the retriever tool
    @tool(response_format="content_and_artifact")
    def retrieve(query: str):
        """Retrieve information related to a query."""
        retrieved_docs = _vector_store.similarity_search(query, k=2)
        serialized = "\n\n".join(
            (f"Source: {doc.metadata}\n" f"Content: {doc.page_content}")
            for doc in retrieved_docs
        )
        return serialized, retrieved_docs
    
    # Combine all tools
    tools = [retrieve]
    
    # Create the agent
    agent = create_tool_calling_agent(_llm, tools, prompt)
    
    # Create the agent executor
    _agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def get_agent_executor() -> AgentExecutor:
    """Get the initialized agent executor"""
    _initialize_components()
    return _agent_executor

def get_vector_store():
    """Get the initialized vector store"""
    _initialize_components()
    return _vector_store

def get_llm():
    """Get the initialized LLM"""
    _initialize_components()
    return _llm
