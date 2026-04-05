# ======================== OLD CODE (commented out) ========================
# from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate
# from langchain.chains import RetrievalQA
# import re
# import os
# from dotenv import load_dotenv
#
# load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
#
# if not GOOGLE_API_KEY:
#     raise ValueError("❌ GOOGLE_API_KEY not found in .env file!")
#
#
# def extract_video_id(url: str) -> str:
#     """
#     Extracts the YouTube video ID from various URL formats.
#     """
#     # Regular expressions to match different YouTube URL formats
#     patterns = [
#         r"(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([^&]+)",
#         r"(?:https?://)?(?:www\.)?youtu\.be/([^?&]+)",
#         r"(?:https?://)?(?:www\.)?youtube\.com/embed/([^?&]+)",
#     ]
#     for pattern in patterns:
#         match = re.match(pattern, url)
#         if match:
#             return match.group(1)
#     return url
#
#
# def fetch_transcript(video_id: str) -> str:
#     try:
#         # Get list of available transcript languages
#         available_transcripts = YouTubeTranscriptApi().list(video_id)
#
#         for transcript_meta in available_transcripts:
#             lang_code = transcript_meta.language_code
#
#             try:
#                 # Try fetching the transcript in that language
#                 transcript_list = YouTubeTranscriptApi().fetch(
#                     video_id, languages=[lang_code]
#                 )
#                 data = " ".join([i.text for i in transcript_list])
#                 print(data)
#                 return data
#             except Exception:
#                 continue  # Try the next language
#
#         return None  # If none of the languages work
#     except TranscriptsDisabled:
#         return None
#     except Exception as e:
#         print(f"Error while fetching transcript: {e}")
#         return None
#
#
# def build_qa_chain(transcript_text: str):
#     # Step 1: Split text
#     documents = RecursiveCharacterTextSplitter(
#         chunk_size=1000, chunk_overlap=200
#     ).create_documents([transcript_text])
#
#     # Step 2: Embedding and vectorstore
#     embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
#     vectorstore = FAISS.from_documents(documents, embedding=embedding)
#     retriever = vectorstore.as_retriever()
#
#     # Step 3: LLM
#     llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
#
#     # Step 4: Prompt
#     prompt = ChatPromptTemplate.from_template(
#         """
#     You are a helpful and honest assistant. Use only the information provided in the context to answer the user's question.
#
#     If the answer cannot be found in the context, respond with:
#     "I'm sorry, but I can't answer that based on the information provided."
#
#     ---
#
#     Context:
#     {context}
#
#     ---
#
#     Question:
#     {question}
#
#     Answer:
#     """
#     )
#
#     # Step 5: QA chain
#     qa_chain = RetrievalQA.from_chain_type(
#         llm=llm,
#         retriever=retriever,
#         chain_type="stuff",
#         chain_type_kwargs={"prompt": prompt},
#     )
#     qa_chain
#     return qa_chain
# ======================== END OF OLD CODE ========================


# ======================== NEW CODE — LangGraph Agent with Memory ========================
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
import re
import os
from dotenv import load_dotenv

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found in .env file!")

# ---------- Model names (change here if deprecated) ----------
EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.5-flash"

# ---------- Module-level state (set after transcript fetch) ----------
_vectorstore = None


# ======================== URL & Transcript Helpers ========================
def extract_video_id(url: str) -> str:
    """Extracts the YouTube video ID from various URL formats."""
    patterns = [
        r"(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([^&]+)",
        r"(?:https?://)?(?:www\.)?youtu\.be/([^?&]+)",
        r"(?:https?://)?(?:www\.)?youtube\.com/embed/([^?&]+)",
    ]
    for pattern in patterns:
        match = re.match(pattern, url)
        if match:
            return match.group(1)
    return url


def fetch_transcript(video_id: str) -> str:
    """Fetch transcript from a YouTube video, trying all available languages."""
    try:
        available_transcripts = YouTubeTranscriptApi().list(video_id)

        for transcript_meta in available_transcripts:
            lang_code = transcript_meta.language_code
            try:
                transcript_list = YouTubeTranscriptApi().fetch(
                    video_id, languages=[lang_code]
                )
                data = " ".join([i.text for i in transcript_list])
                return data
            except Exception:
                continue

        return None
    except TranscriptsDisabled:
        return None
    except Exception as e:
        print(f"Error while fetching transcript: {e}")
        return None


# Max chunks to embed at once (free tier allows 100 embedding requests/min)
MAX_CHUNKS = 80


# ======================== Build Vectorstore ========================
def build_vectorstore(transcript_text: str):
    """Chunk the transcript, embed it, and store in FAISS vectorstore."""
    global _vectorstore

    documents = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).create_documents([transcript_text])

    if not documents:
        return "❌ Transcript produced no text chunks."

    # Cap chunks to stay within free tier embedding limit
    trimmed = False
    total_docs = len(documents)
    if total_docs > MAX_CHUNKS:
        documents = documents[:MAX_CHUNKS]
        trimmed = True

    try:
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        _vectorstore = FAISS.from_documents(documents, embedding=embeddings)
        if trimmed:
            return (
                f"✅ Transcript indexed — but only **{MAX_CHUNKS}/{total_docs} chunks** "
                f"were used to stay within the free API limit."
            )
        return f"✅ Transcript indexed — {len(documents)} chunks created."
    except Exception as e:
        error_str = str(e).lower()
        if "429" in error_str or "quota" in error_str or "rate" in error_str or "resource" in error_str:
            return (
                "⏳ **Embedding rate limit exceeded!**\n\n"
                "The free Gemini API allows **100 embedding requests per minute**.\n\n"
                "Please wait **30 seconds** and try again. 🙏"
            )
        if "deprecated" in error_str or "not found" in error_str or "no longer" in error_str or "decommission" in error_str:
            return (
                f"⚠️ **Embedding model `{EMBEDDING_MODEL}` is deprecated or unavailable!**\n\n"
                f"Please update the `EMBEDDING_MODEL` variable in `rag_pipeline_yt.py` "
                f"to a supported model.\n\n"
                f"Check latest models at: https://ai.google.dev/gemini-api/docs/models"
            )
        return f"❌ Error building vectorstore: {e}"


# ======================== Agent Tools ========================
@tool
def search_video(query: str) -> str:
    """Search the YouTube video transcript for information relevant to the user's query.
    Use this tool whenever the user asks a specific question about the video content.
    Returns the most relevant text passages from the transcript."""
    if _vectorstore is None:
        return "No video transcript has been loaded yet."
    docs = _vectorstore.similarity_search(query, k=4)
    if not docs:
        return "No relevant information found in the video for this query."
    results = []
    for i, doc in enumerate(docs, 1):
        results.append(f"[Passage {i}]:\n{doc.page_content}")
    return "\n\n".join(results)


@tool
def summarize_video() -> str:
    """Generate a summary of the entire YouTube video transcript.
    Use this tool when the user asks for a summary, overview, or gist of the video."""
    if _vectorstore is None:
        return "No video transcript has been loaded yet."
    docs = _vectorstore.similarity_search(" ", k=12)
    combined = "\n\n".join([doc.page_content for doc in docs])
    return f"Here are the key passages from the video transcript to summarize:\n\n{combined}"


# ======================== Agent Creation ========================
SYSTEM_PROMPT = """You are a helpful YouTube video assistant. You answer questions about a YouTube video based on its transcript.

**Rules:**
- ALWAYS use the `search_video` tool to find relevant information before answering a specific question.
- Use the `summarize_video` tool when the user asks for a summary or overview.
- Base your answers ONLY on the information returned by the tools. Do not make up information.
- If the tools return no relevant information, say so honestly.
- Be concise but thorough in your answers.
- Use bullet points and formatting to make answers easy to read.
"""


def create_yt_agent():
    """Create a new LangGraph ReAct agent with YouTube tools and in-memory chat history."""
    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.7)
    memory = MemorySaver()

    agent = create_react_agent(
        model=llm,
        tools=[search_video, summarize_video],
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
                f"Please update the `LLM_MODEL` variable in `rag_pipeline_yt.py` "
                f"to a supported model.\n\n"
                f"Check latest models at: https://ai.google.dev/gemini-api/docs/models"
            )
        raise

    messages = response.get("messages", [])
    if not messages:
        return "⚠️ The agent could not generate a response. Please try again."
    ai_message = messages[-1]
    return ai_message.content
