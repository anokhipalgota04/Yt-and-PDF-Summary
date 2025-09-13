import streamlit as st


frontend_pdf= st.Page('frontend_pdf.py',title='PDF SUMMARIZER')
frontend_yt= st.Page('frontend_yt.py',title='Youtube Video SUMMARIZER')
# frontend_ml= st.Page('frontend_ml.py',title='ML Preprocessing Tool')
page = st.navigation([frontend_pdf,frontend_yt])
page.run()