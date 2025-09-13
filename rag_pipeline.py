from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA
import re
import os
os.environ["GOOGLE_API_KEY"] = "AIzaSyB0B6KicYYKJXzpclXlSaZ0WsBAIWUbSqg"



def extract_video_id(url: str) -> str:
    """
    Extracts the YouTube video ID from various URL formats.
    """
    # Regular expressions to match different YouTube URL formats
    patterns = [
        r"(?:https?://)?(?:www\.)?youtube\.com/watch\?v=([^&]+)",
        r"(?:https?://)?(?:www\.)?youtu\.be/([^?&]+)",
        r"(?:https?://)?(?:www\.)?youtube\.com/embed/([^?&]+)"
    ]
    for pattern in patterns:
        match = re.match(pattern, url)
        if match:
            return match.group(1)
    return url 

# def fetch_transcript(video_id: str) -> str:
#     try:
#         print(video_id)
#         getlanguage = YouTubeTranscriptApi().list(video_id)
#         for i in getlanguage:
#             lang=i.language_code
#             print(i.language_code,i.language)
#             transcript_list = YouTubeTranscriptApi().fetch(video_id,languages=[lang])
#             data =  " ".join([item['text'] for item in transcript_list])
#             print(data)
#             return data
#     except TranscriptsDisabled:
#         return None
    





def fetch_transcript(video_id: str) -> str:
    try:
        # Get list of available transcript languages
        available_transcripts = YouTubeTranscriptApi().list(video_id)

        for transcript_meta in available_transcripts:
            lang_code = transcript_meta.language_code

            try:
                # Try fetching the transcript in that language
                transcript_list = YouTubeTranscriptApi().fetch(video_id, languages=[lang_code])
                data =" ".join([ i.text for i in transcript_list])
                print(data)
                # If successful, return the combined transcript
                # " ".join([item['text'] for item in transcript_list])
                return data
            except Exception:
                continue  # Try the next language

        return None  # If none of the languages work
    except TranscriptsDisabled:
        return None
    except Exception as e:
        print(f"Error while fetching transcript: {e}")
        return None

def build_qa_chain(transcript_text: str):
    # Step 1: Split text
    documents = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).create_documents([transcript_text])

    # Step 2: Embedding and vectorstore
    embedding = GoogleGenerativeAIEmbeddings(model='models/embedding-001')
    vectorstore = FAISS.from_documents(documents, embedding=embedding)
    retriever = vectorstore.as_retriever()

    # Step 3: LLM
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.7)

    # Step 4: Prompt
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful and honest assistant. Use only the information provided in the context to answer the user's question.

    If the answer cannot be found in the context, respond with:
    "I'm sorry, but I can't answer that based on the information provided."

    ---

    Context:
    {context}

    ---

    Question:
    {question}

    Answer:
    """)

    # Step 5: QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type='stuff',
        chain_type_kwargs={'prompt': prompt}
    )
    qa_chain
    return qa_chain




  
    