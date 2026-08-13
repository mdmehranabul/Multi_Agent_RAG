from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from langchain_core.tools import tool

# Metadata filtering
from qdrant_client.models import Filter, FieldCondition, MatchValue

from scripts.schema import ChunkMetadata

COLLECTION_NAME = "financial_docs"
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash"

RERANKER_MODEL = "BAAI/bge-reranker-base"

llm = ChatGoogleGenerativeAI(model = LLM_MODEL)

embeddings = GoogleGenerativeAIEmbeddings(model = EMBEDDING_MODEL)

sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")

vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    sparse_embedding=sparse_embeddings,
    collection_name=COLLECTION_NAME,
    url = "http://localhost:6333",
    retrieval_mode=RetrievalMode.HYBRID
)

vector_store.client.get_collection(collection_name = COLLECTION_NAME)

# ### Filter Extraction with LLM

def extract_filters(user_query: str):

    prompt = f"""
            Extract metadata filters from the query. Return None for fields not mentioned.

                USER QUERY : {user_query}

                COMPANY_MAPPINGS:
                - Amazon/AMZN -> amazon
                - Google/Alphabet/GOOGL/GOOG -> google
                - Apple/AAPL -> apple
                - Microsoft/MSFT -> microsoft
                - Tesla/TSLA -> tesla
                - Nvidia/NVDA -> nvidia
                - Meta/Facebook/FB -> meta

                DOC TYPE:
                - Annual report -> 10-k
                - Quarterly report -> 10-q
                - Current report -> 8-k

                EXAMPLES:
                "Amazon Q3 2024 revenue" -> {{"company_name: "amazon", "doc_type":"10-q", "fiscal_year":2024, "fiscal_quarter":"q3"}}
                "Apple 2023 annual report" -> {{"company_name: "apple", "doc_type":"10-", "fiscal_year":2023}}
                "Tesla profitability" -> {{"company_name":"tesla"}}

                Extract metadata:
            """

    structured_llm = llm.with_structured_output(ChunkMetadata)

    metadata = structured_llm.invoke(prompt)

    if metadata:
        filters = metadata.model_dump(exclude_none = True)
    else:
        filter = {}

    return filters


# ### Retrieval Functions

@tool
def hybrid_search(query: str, k: int=5):
    """
    Perform hybrid search (dense + search vectors)

    Args:
        query: Search query
        k: Number of results
        filters: Optional filters like {"company_name": "amazon", "fiscal_year":2024}
    
    Returns:
        List of Document objects
    """

    filters = extract_filters(query)

    qdrant_filter = None

    if filters:
        condition = [FieldCondition(key = f"metadata.{key}", match = MatchValue(value=value)) for key, value in filters.items()]
        qdrant_filter = Filter(must=condition) 

    results = vector_store.similarity_search(query=query, k = k, filter=qdrant_filter)

    return results


from langchain_community.cross_encoders import HuggingFaceCrossEncoder


def rerank_results(query: str, documents: list, top_k: int =5):
    """
    Rerank documents using cross-encoder.
    
    Args:
        query: Search query
        documents: List of Document objects
        top_k: Number of top results to return
    
    Returns:
        List of (score, Document) tuples sorted by relevance
    """

    reranker = HuggingFaceCrossEncoder(model_name= RERANKER_MODEL, model_kwargs = {'device': 'cpu'})

    query_doc_pairs = [(query, doc.page_content)  for doc in documents]

    scores = reranker.score(query_doc_pairs)

    reranked = sorted(zip(scores, documents), key = lambda x:x[0], reverse = True)
    reranked = reranked[:top_k]
    
    return [doc for _, doc in reranked]


import subprocess
import sys

@tool
def live_finance_researcher(query: str):
    """
    Research live stock data using Yahoo Finance MCP.
    
    Use this tool to get:
    - Current stock prices and real-time market data
    - Latest financial news
    - Stock recommendations and analyst ratings
    - Option chains and expiration dates
    - Recent stock actions (splits, dividends)
    
    Args:
        query: The financial research question about current market data
        
    Returns:
        Research results from Yahoo Finance
    """

    code = f"""
import asyncio
from scripts.yahoo_mcp import finance_research

result = asyncio.run(finance_research({query!r}))
print(result)
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )

    return result.stdout.strip()

@tool
def think_tool(reflection: str) -> str:
    """
    Tool or strategic reflection on research progress and decision-making.

    Use this tool after each search to analyze results and plan next steps systematically.
    This creates a deliberate pause in the research workflow for quality decision-making.

    When to use:
    - After receiving search results: What key information did I find?
    - Before deciding next steps: Do I have enough to answer comprehensively?
    - When assessing research gaps: What specific information am I still missing?
    - Before concluding research: Can I provide a complete answer now?

    Reflection should address:
    1. Analysis of current findings - What concrete information have I gathered?
    2. Gap assessment - What crucial information is still missing?
    3. Quality evaluation - Do I have sufficient evidence/examples for a good answer?
    4. Strategic decision - Should I continue searching or provide my answer?

    Args:
        reflection: Your detailed reflection on research progress, findings, gaps, and next steps

    Returns:
        Confirmation that reflection was recorded for decision-making 
    """
    return f"Reflection recorded: {reflection}"