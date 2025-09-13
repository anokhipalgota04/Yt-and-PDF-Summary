
from langchain_community.document_loaders import PyPDFLoader
import os
from langchain.chains.summarize import load_summarize_chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tempfile
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI

from  langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate



os.environ["GOOGLE_API_KEY"] = "AIzaSyB0B6KicYYKJXzpclXlSaZ0WsBAIWUbSqg"
db=None
llm=ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.7)


def upload_pdf(data):
    global db
    try:
        with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as temp_file:
            temp_file.write(data.read())
            temp_path=temp_file.name


        pdf=PyPDFLoader(temp_path).load()
        print(len(pdf))
        chunks=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200).split_documents(pdf)
        print(len(chunks))
        embed=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        db = FAISS.from_documents(documents=chunks,embedding=embed)
        
        return 'PDF SUCCESSFULLY LOADED'
    except Exception as e:
        return f'Error in loading dataset - {e}'


def model_intialize():
    global db
    try:
        if db is None:
            return None, "⚠️ No document database found. Please upload a PDF first."
        prompt=ChatPromptTemplate.from_template(

    """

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
        retriver= db.as_retriever()
        qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriver,
        chain_type='stuff',
        chain_type_kwargs={'prompt':prompt}
        )
        
        return qa_chain,None

    except  Exception as e:
        return None,f'Error in loading dataset - {e}' 


def get_summary_from_pdf():
    if db is None:
        return "Please upload a PDF first."
    # Get all documents from the FAISS vectorstore
    docs = db.similarity_search(" ", k=10)  # Fetch all or top docs

    summarize_chain = load_summarize_chain(
       
        llm=llm,
        chain_type="map_reduce",  # or "refine"
    )
    return summarize_chain.run(docs)


def question_refine(user_input):
        
 

        template = """
        You are an assistant that improves vague user questions.
        If there is any spelling error do correct that
        Original question: {question}

        Improved question:"""

        prompt = PromptTemplate.from_template(template)
        chain = LLMChain(llm=llm    , prompt=prompt)
        improved = chain.run({"question": user_input})
        return improved
