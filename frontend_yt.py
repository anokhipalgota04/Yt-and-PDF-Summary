import streamlit as st

from rag_pipeline import build_qa_chain, extract_video_id, fetch_transcript
import os


st.title('Welcome to Youtube Video Summarizer Tool')
st.caption('Best Tool for Asking any queries for a given youtube link')
video_url = st.text_input('Enter Youtube Link URL')
query = st.text_input("Ask a question or request a summary:")

# def build_model():
#     if video_url:
#         st.video(video_url)

#         try:
#             video_id = extract_video_id(video_url)
#             with st.spinner("Fetching transcript..."):
#                 transcript=fetch_transcript(video_id)
#                 if transcript:
#                     with st.spinner("Building QA chain..."):
#                         qa_chain = build_qa_chain(transcript)
#                     st.success('Model is build..')
#                     return True
#                 else:
#                     st.error('Transcript not available for this video.')
#                     return False
                
#         except  Exception  as e:
#             st.error(f'Error {e}')
#             return False

# if query and build_model:
#     with st.spinner('Generating answere..'):
#         answere = qa_chain.invoke(query)
#         st.success('Answere.')
#         st.write(answere['result'])
                    
def initialize_model(video_url):
    video_id = extract_video_id(video_url)

    if "video_id" not in st.session_state or st.session_state.video_id != video_id:
        st.session_state.video_id = video_id
        st.session_state.qa_chain = None  # reset old chain if new video

        with st.spinner("Fetching transcript..."):
            transcript = fetch_transcript(video_id)

        if transcript:
            with st.spinner("Building QA chain..."):
                qa_chain = build_qa_chain(transcript)
                st.session_state.qa_chain = qa_chain
                st.success("Model built successfully.")
        else:
            st.error("Transcript not available for this video.")

if video_url:
    st.video(video_url)
    initialize_model(video_url)

if query:
    if "qa_chain" in st.session_state and st.session_state.qa_chain:
        with st.spinner("Generating answer..."):
            answer = st.session_state.qa_chain.invoke(query)
            st.success("Here's the answer:")
            st.write(answer["result"])
    else:
        st.warning("Please wait for the model to finish building or check your video link.")

