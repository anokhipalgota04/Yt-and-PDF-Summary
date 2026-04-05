# ======================== OLD CODE (commented out) ========================
# from langchain_community.document_loaders import PyPDFLoader
# import os
# from langchain.chains.summarize import load_summarize_chain
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# import tempfile
# from langchain_community.vectorstores import FAISS
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
#
# from langchain_core.prompts import ChatPromptTemplate
# from langchain.chains import RetrievalQA
# from langchain.chains import LLMChain
# from langchain.prompts import PromptTemplate
#
# from dotenv import load_dotenv
#
# load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
#
# if not GOOGLE_API_KEY:
#     raise ValueError("❌ GOOGLE_API_KEY not found in .env file!")
#
# db = None
# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
#
#
# def upload_pdf(data):
#     global db
#     try:
#         with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
#             temp_file.write(data.read())
#             temp_path = temp_file.name
#
#         pdf = PyPDFLoader(temp_path).load()
#         print(len(pdf))
#         chunks = RecursiveCharacterTextSplitter(
#             chunk_size=1000, chunk_overlap=200
#         ).split_documents(pdf)
#         print(len(chunks))
#         embed = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
#         db = FAISS.from_documents(documents=chunks, embedding=embed)
#
#         return "PDF SUCCESSFULLY LOADED"
#     except Exception as e:
#         return f"Error in loading dataset - {e}"
#
#
# def model_intialize():
#     global db
#     try:
#         if db is None:
#             return None, "⚠️ No document database found. Please upload a PDF first."
#         prompt = ChatPromptTemplate.from_template(
#             """
#
#     You are a helpful and honest assistant. Use only the information provided in the context to answer the user's question.
#         If the answer cannot be found in the context, respond with:
#         "I'm sorry, but I can't answer that based on the information provided."
#
#         ---
#
#         Context:
#         {context}
#
#         ---
#
#         Question:
#         {question}
#
#         Answer:
#
#
#     """
#         )
#         retriver = db.as_retriever()
#         qa_chain = RetrievalQA.from_chain_type(
#             llm=llm,
#             retriever=retriver,
#             chain_type="stuff",
#             chain_type_kwargs={"prompt": prompt},
#         )
#
#         return qa_chain, None
#
#     except Exception as e:
#         return None, f"Error in loading dataset - {e}"
#
#
# def get_summary_from_pdf():
#     if db is None:
#         return "Please upload a PDF first."
#     # Get all documents from the FAISS vectorstore
#     docs = db.similarity_search(" ", k=10)  # Fetch all or top docs
#
#     summarize_chain = load_summarize_chain(
#         llm=llm,
#         chain_type="map_reduce",  # or "refine"
#     )
#     return summarize_chain.run(docs)
#
#
# def question_refine(user_input):
#
#     template = """
#         You are an assistant that improves vague user questions.
#         If there is any spelling error do correct that
#         Original question: {question}
#
#         Improved question:"""
#
#     prompt = PromptTemplate.from_template(template)
#     chain = LLMChain(llm=llm, prompt=prompt)
#     improved = chain.run({"question": user_input})
#     return improved
# ======================== END OF OLD CODE ========================


# ======================== NEW CODE — LangGraph Agent with Memory ========================
import os
import tempfile

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file!")

# ---------- Model names (change here if deprecated) ----------
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

# ---------- Module-level state (set after PDF upload) ----------
_vectorstore = None


# Max chunks to embed at once (free tier allows 100 embedding requests/min)
MAX_CHUNKS = 80


# ======================== PDF Upload ========================
def upload_pdf(data):
    """Load a PDF, chunk it, embed it, and store in a FAISS vectorstore."""
    global _vectorstore
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(data.read())
            tmp_path = tmp.name

        pages = PyPDFLoader(tmp_path).load()
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        ).split_documents(pages)

        if not chunks:
            return "❌ PDF has no extractable text. It may be a scanned/image-only PDF."

        # Cap chunks to stay within free tier embedding limit
        trimmed = False
        total_chunks = len(chunks)
        if total_chunks > MAX_CHUNKS:
            chunks = chunks[:MAX_CHUNKS]
            trimmed = True

        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        _vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)

        if trimmed:
            return (
                f"✅ PDF loaded — {len(pages)} pages, but only **{MAX_CHUNKS}/{total_chunks} chunks** "
                f"were indexed to stay within the free API limit.\n\n"
                f"The first ~{MAX_CHUNKS} sections of the document are searchable."
            )
        return f"✅ PDF loaded successfully — {len(pages)} pages, {len(chunks)} chunks indexed."
    except Exception as e:
        error_str = str(e).lower()
        if "429" in error_str or "quota" in error_str or "rate" in error_str or "resource" in error_str:
            return (
                "⏳ **Embedding rate limit exceeded!**\n\n"
                "The free Gemini API allows **100 embedding requests per minute**.\n\n"
                "Please wait **30 seconds** and try uploading again. 🙏"
            )
        if "deprecated" in error_str or "not found" in error_str or "no longer" in error_str or "decommission" in error_str:
            return (
                f"⚠️ **Embedding model `{EMBEDDING_MODEL}` is deprecated or unavailable!**\n\n"
                f"Please update the `EMBEDDING_MODEL` variable in `rag_pipeline_pdf.py` "
                f"to a supported model.\n\n"
                f"Check latest models at: https://ai.google.dev/gemini-api/docs/models"
            )
        return f"❌ Error loading PDF: {e}"


# ======================== Agent Tools ========================
@tool
def search_pdf(query: str) -> str:
    """Search the uploaded PDF for information relevant to the user's query.
    Use this tool whenever the user asks a specific question about the PDF content.
    Returns the most relevant text passages from the document."""
    if _vectorstore is None:
        return "No PDF has been uploaded yet. Please upload a PDF first."
    docs = _vectorstore.similarity_search(query, k=4)
    if not docs:
        return "No relevant information found in the PDF for this query."
    results = []
    for i, doc in enumerate(docs, 1):
        results.append(f"[Passage {i}]:\n{doc.page_content}")
    return "\n\n".join(results)


@tool
def summarize_pdf() -> str:
    """Generate a summary of the entire uploaded PDF document.
    Use this tool when the user asks for a summary, overview, or gist of the document."""
    if _vectorstore is None:
        return "No PDF has been uploaded yet. Please upload a PDF first."
    docs = _vectorstore.similarity_search(" ", k=12)
    combined = "\n\n".join([doc.page_content for doc in docs])
    return f"Here are the key passages from the document to summarize:\n\n{combined}"


# ======================== Agent Creation ========================
SYSTEM_PROMPT = """You are a helpful PDF assistant. You answer questions about a PDF document that has been uploaded by the user.

**Rules:**
- ALWAYS use the `search_pdf` tool to find relevant information before answering a specific question.
- Use the `summarize_pdf` tool when the user asks for a summary or overview.
- Base your answers ONLY on the information returned by the tools. Do not make up information.
- If the tools return no relevant information, say so honestly.
- Be concise but thorough in your answers.
- Use bullet points and formatting to make answers easy to read.
"""


def create_pdf_agent():
    """Create a new LangGraph ReAct agent with PDF tools and in-memory chat history."""
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.7)
    memory = MemorySaver()

    agent = create_react_agent(
        model=llm,
        tools=[search_pdf, summarize_pdf],
        prompt=SYSTEM_PROMPT,
        checkpointer=memory,
    )
    return agent


def invoke_agent(agent, user_message: str, thread_id: str) -> str:
    """Send a message to the agent and get the final response text."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config=config,
        )
    except Exception as e:
        error_str = str(e).lower()
        if "429" in error_str or "resource" in error_str or "rate" in error_str or "quota" in error_str:
            return (
                "⏳ **API rate limit exceeded!**\n\n"
                "The free Gemini API has a limit of **10 requests per minute**.\n\n"
                "Please wait **1–2 minutes** and try again. Your chat history is saved — "
                "just re-type your question after the cooldown. 🙏"
            )
        if "deprecated" in error_str or "not found" in error_str or "no longer" in error_str or "decommission" in error_str:
            return (
                f"⚠️ **LLM model `{LLM_MODEL}` is deprecated or unavailable!**\n\n"
                f"Please update the `LLM_MODEL` variable in `rag_pipeline_pdf.py` "
                f"to a supported model.\n\n"
                f"Check latest models at: https://ai.google.dev/gemini-api/docs/models"
            )
        raise  # Re-raise if it's not a known error

    # Safety check — handle empty or missing messages
    messages = response.get("messages", [])
    if not messages:
        return "⚠️ The agent could not generate a response. Please try again."
    ai_message = messages[-1]
    return ai_message.content
