# ======================== OLD CODE (commented out) ========================
# import streamlit as st
#
# from rag_pipeline_pdf import get_summary_from_pdf, model_intialize, question_refine, upload_pdf
# st.title('Best Tool for PDF SUMMARIZER ')
# st.caption('Ask any question and our Model is ready to get you the besttt answers..')
#
# pdf_upload = st.file_uploader(label='Upload Your PDF ',type=['.pdf'])
# question = st.chat_input('Ask any question related to PDF ..')
# st.markdown("""
# **Tips for better results:**
# - Ask specific questions like *"What is the conclusion of the report?"*
# - Use keywords from the document
# - Mention sections or topics
# """)
# def pdf_done(pdf):
#     try:
#
#         current_pdf_name = pdf.name
#
#         if st.session_state.get("pdf_name") != current_pdf_name:
#             st.session_state.pdf_name = current_pdf_name
#             st.session_state.qa_chain = None
#             if pdf is not None:
#                 with st.spinner('Uploading PDF into model'):
#
#                     data = upload_pdf(pdf)
#                     st.success('Document Uploaded Successfully')
#                     st.write(data)
#                     if data :
#                         with st.spinner('Building Model..'):
#                             qa_chain, error_msg = model_intialize()
#                             if error_msg:
#                                 st.error(error_msg)
#                             else:
#                                 st.session_state.qa_chain = qa_chain
#                                 st.success('Model Built Successfully')
#     except Exception as e:
#
#         return f'Error : {e}'
#
# if pdf_upload:
#     pdf_done(pdf_upload)
#
#
#
# else:
#     st.warning('Upload Your File')
#
#
#
#
#
# if question:
#
#         if "summary" in question.lower() or "summarize" in question.lower():
#             with st.spinner("Generating summary..."):
#
#                 summary = get_summary_from_pdf()
#                 st.success("Summary generated.")
#                 st.write(summary)
#         else:
#
#
#             if "qa_chain" in st.session_state and st.session_state.qa_chain:
#                 with st.spinner('Generating answere...'):
#                     answere=st.session_state.qa_chain.invoke(question_refine(question))
#                     st.success('Answere generated Successfully')
#                     st.write(answere['result'])
#             else:
#                 st.warning("Please wait for the model to finish building or check your PDF.")
#
# else:
#     st.warning('Write the question in input box')
# ======================== END OF OLD CODE ========================


# ======================== NEW CODE — Chat UI with Agent ========================
import uuid
import streamlit as st

from rag_pipeline_pdf import create_pdf_agent, invoke_agent, upload_pdf

st.title("📄 PDF Summarizer & Q&A")
st.caption("Upload a PDF and chat with it — ask questions, get summaries, have a conversation!")

# ======================== Sidebar: PDF Upload ========================
with st.sidebar:
    st.header("📁 Upload PDF")
    pdf_upload = st.file_uploader("Choose a PDF file", type=[".pdf"])

    if pdf_upload:
        current_pdf = pdf_upload.name

        # Only re-process if a new PDF is uploaded
        if st.session_state.get("pdf_name") != current_pdf:
            with st.spinner("Processing PDF..."):
                result = upload_pdf(pdf_upload)

            if "✅" in result:
                st.success(result)
                # Reset everything for the new document
                st.session_state.pdf_name = current_pdf
                st.session_state.pdf_agent = create_pdf_agent()
                st.session_state.pdf_thread_id = str(uuid.uuid4())
                st.session_state.pdf_messages = []
            else:
                st.error(result)
        else:
            st.info(f"📄 **{current_pdf}** loaded")

    st.divider()
    st.markdown(
        """
**💡 Tips:**
- Ask specific questions about the PDF
- Say **"summarize"** for a full document summary
- Ask follow-up questions — the chat remembers context!
"""
    )

# ======================== Chat History Display ========================
# Initialize messages list if not present
if "pdf_messages" not in st.session_state:
    st.session_state.pdf_messages = []

# Render all past messages
for msg in st.session_state.pdf_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ======================== Chat Input ========================
if prompt := st.chat_input("Ask anything about your PDF..."):
    # Check if agent is ready
    if "pdf_agent" not in st.session_state or st.session_state.pdf_agent is None:
        st.warning("⚠️ Please upload a PDF first!")
    else:
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.pdf_messages.append({"role": "user", "content": prompt})

        # Get agent response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = invoke_agent(
                        st.session_state.pdf_agent,
                        prompt,
                        st.session_state.pdf_thread_id,
                    )
                    st.markdown(response)
                except Exception as e:
                    response = f"❌ Error: {e}"
                    st.error(response)

        st.session_state.pdf_messages.append({"role": "assistant", "content": response})
