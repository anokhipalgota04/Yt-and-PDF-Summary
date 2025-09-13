import streamlit as st

from rag_pipeline_pdf import get_summary_from_pdf, model_intialize, question_refine, upload_pdf
st.title('Best Tool for PDF SUMMARIZER ')
st.caption('Ask any question and our Model is ready to get you the besttt answers..')

pdf_upload = st.file_uploader(label='Upload Your PDF ',type=['.pdf'])
question = st.chat_input('Ask any question related to PDF ..')
st.markdown("""
**Tips for better results:**
- Ask specific questions like *"What is the conclusion of the report?"*
- Use keywords from the document
- Mention sections or topics
""")
def pdf_done(pdf):
    try:
        
        current_pdf_name = pdf.name

        if st.session_state.get("pdf_name") != current_pdf_name:
            st.session_state.pdf_name = current_pdf_name
            st.session_state.qa_chain = None
            if pdf is not None:
                with st.spinner('Uploading PDF into model'):

                    data = upload_pdf(pdf)
                    st.success('Document Uploaded Successfully')
                    st.write(data)
                    if data :
                        with st.spinner('Building Model..'):
                            qa_chain, error_msg = model_intialize()
                            if error_msg:
                                st.error(error_msg)
                            else:
                                st.session_state.qa_chain = qa_chain
                                st.success('Model Built Successfully')
    except Exception as e:
                    
        return f'Error : {e}'
                                    
if pdf_upload:
    pdf_done(pdf_upload)

    
    
else:
    st.warning('Upload Your File')




        
if question:
        
        if "summary" in question.lower() or "summarize" in question.lower():
            with st.spinner("Generating summary..."):

                summary = get_summary_from_pdf()
                st.success("Summary generated.")
                st.write(summary)
        else:
        

            if "qa_chain" in st.session_state and st.session_state.qa_chain:
                with st.spinner('Generating answere...'):
                    answere=st.session_state.qa_chain.invoke(question_refine(question))
                    st.success('Answere generated Successfully')
                    st.write(answere['result'])
            else:
                st.warning("Please wait for the model to finish building or check your PDF.")

else:
    st.warning('Write the question in input box')
