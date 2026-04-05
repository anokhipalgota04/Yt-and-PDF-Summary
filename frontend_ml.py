import streamlit as st

from rag_pipeline_ml import upload_csv, upload_excel

st.title('Best Tool For Prepocessing Your ML Dataset... ')
st.markdown('Dataset can be of type csv or xlsx file..')

input_file = st.file_uploader(label='Upload csv or excel file',type=['.csv','.xlsx'])
# st.write(input_file)

if input_file:
    extension = input_file.name.split('.')[1]
    if extension == 'xlsx':
        file =upload_excel(input_file) 
        st.write(file)
    else:
        file =upload_csv(input_file) 
        st.write(file)

        
