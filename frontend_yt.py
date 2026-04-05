# ======================== OLD CODE (commented out) ========================
# import streamlit as st
#
# from rag_pipeline import build_qa_chain, extract_video_id, fetch_transcript
#
#
# st.title("Welcome to Youtube Video Summarizer Tool")
# st.caption("Best Tool for Asking any queries for a given youtube link")
# video_url = st.text_input("Enter Youtube Link URL")
# query = st.text_input("Ask a question or request a summary:")
#
# def initialize_model(video_url):
#     video_id = extract_video_id(video_url)
#
#     if "video_id" not in st.session_state or st.session_state.video_id != video_id:
#         st.session_state.video_id = video_id
#         st.session_state.qa_chain = None  # reset old chain if new video
#
#         with st.spinner("Fetching transcript..."):
#             transcript = fetch_transcript(video_id)
#
#         if transcript:
#             with st.spinner("Building QA chain..."):
#                 qa_chain = build_qa_chain(transcript)
#                 st.session_state.qa_chain = qa_chain
#                 st.success("Model built successfully.")
#         else:
#             st.error("Transcript not available for this video.")
#
#
# if video_url:
#     st.video(video_url)
#     initialize_model(video_url)
#
#
# if query:
#     if "qa_chain" in st.session_state and st.session_state.qa_chain:
#         with st.spinner("Generating answer..."):
#             answer = st.session_state.qa_chain.invoke(query)
#             st.success("Here's the answer:")
#             st.write(answer["result"])
#     else:
#         st.warning(
#             "Please wait for the model to finish building or check your video link."
#         )
# ======================== END OF OLD CODE ========================


# ======================== NEW CODE — Chat UI with Agent ========================
import uuid
import streamlit as st

from rag_pipeline_yt import (
    create_yt_agent,
    invoke_agent,
    extract_video_id,
    fetch_transcript,
    build_vectorstore,
)

st.title("🎬 YouTube Video Q&A")
st.caption("Paste a YouTube link and chat with the video — ask questions, get summaries, have a conversation!")

# ======================== Sidebar: Video Input ========================
with st.sidebar:
    st.header("🔗 YouTube Video")
    video_url = st.text_input("Paste YouTube URL here")

    if video_url:
        video_id = extract_video_id(video_url)

        # Only re-process if a new video is entered
        if st.session_state.get("video_id") != video_id:
            st.video(video_url)

            with st.spinner("Fetching transcript..."):
                transcript = fetch_transcript(video_id)

            if transcript:
                with st.spinner("Building knowledge base..."):
                    result = build_vectorstore(transcript)

                if "✅" in result:
                    st.success(result)
                    st.session_state.video_id = video_id
                    st.session_state.yt_agent = create_yt_agent()
                    st.session_state.yt_thread_id = str(uuid.uuid4())
                    st.session_state.yt_messages = []
                else:
                    st.error(result)
            else:
                st.error("❌ Transcript not available for this video. It may not have captions enabled.")
        else:
            st.video(video_url)
            st.info("🎬 Video loaded")

    st.divider()
    st.markdown(
        """
**💡 Tips:**
- Ask specific questions about the video
- Say **"summarize"** for a full video summary
- Ask follow-up questions — the chat remembers context!
"""
    )

# ======================== Chat History Display ========================
if "yt_messages" not in st.session_state:
    st.session_state.yt_messages = []

for msg in st.session_state.yt_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ======================== Chat Input ========================
if prompt := st.chat_input("Ask anything about the video..."):
    if "yt_agent" not in st.session_state or st.session_state.yt_agent is None:
        st.warning("⚠️ Please paste a YouTube URL first!")
    else:
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.yt_messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = invoke_agent(
                        st.session_state.yt_agent,
                        prompt,
                        st.session_state.yt_thread_id,
                    )
                    st.markdown(response)
                except Exception as e:
                    response = f"❌ Error: {e}"
                    st.error(response)

        st.session_state.yt_messages.append({"role": "assistant", "content": response})
