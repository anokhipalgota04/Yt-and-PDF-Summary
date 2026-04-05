# # %%
# import os 
# os.environ["GOOGLE_API_KEY"]="AIzaSyB0B6KicYYKJXzpclXlSaZ0WsBAIWUbSqg"



# # %%
# # %pip install -q youtube-transcript-api langchain-community  faiss-cpu tiktoken python-dotenv

# # # %%
# # %pip show youtube_transcript_api

# # %%
# from youtube_transcript_api import YouTubeTranscriptApi,TranscriptsDisabled
# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import FAISS
# from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
# from langchain_core.prompts import ChatPromptTemplate

# # %%
# video_id = 'J5_-l7WIO_w'
# try:
#   getlanguage = YouTubeTranscriptApi().list(video_id)
#   YouTubeTranscriptApi()
#   for i in getlanguage:



#     lang=i.language_code
#     print(i.language_code,i.language)

#   transcript_list = YouTubeTranscriptApi().fetch(video_id,languages=[f'{lang}'])
  
# except TranscriptsDisabled:
#   print("No captions available for this video.")
  


# # %%
# transcript_list

# # %%
# data =" ".join([ i.text for i in transcript_list])

# # %%
# data


# # %%
# data_splitted = RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200).create_documents([data])


# # %%
# data_splitted

# # %%
# len(data_splitted)

# # %%
# data_splitted[0]

# # %%
# #Generate embedding
# embedding = GoogleGenerativeAIEmbeddings(model='models/embedding-001')



# # %%
# vectorestore = FAISS.from_documents(documents=data_splitted,embedding=embedding)

# # %%
# vectorestore.index_to_docstore_id

# # %%
# vectorestore.get_by_ids(['d8107710-8dfe-4756-8800-94c4dc476fcd'])

# # %%
# retriever = vectorestore.as_retriever()

# # %%
# retriever.invoke('what is rag?')

# # %%
# llm =ChatGoogleGenerativeAI(model="gemini-2.0-flash",temperature = 2)


# # %%




# prompt = ChatPromptTemplate.from_template("""
# You are a helpful and honest assistant. Use only the information provided in the context to answer the user's question.

# If the answer cannot be found in the context, respond with:
# "I'm sorry, but I can't answer that based on the information provided."

# ---

# Context:
# {context}

# ---

# Question:
# {question}

# Answer:
# """)


# # %%
# from langchain.chains import RetrievalQA

# qa_chain= RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever = retriever,
#     chain_type = 'stuff',
#     chain_type_kwargs={'prompt': prompt}
# )

# # %%
# qa_chain.invoke('what is rag?')

# # %%
# qa_chain.invoke('Give me complete summary of the video?')

# # %%
# qa_chain.invoke('Tell me the steps to make this project?')

# # %%



