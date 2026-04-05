from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
import tempfile

def upload_csv(file_upload):
    try:
        with tempfile.NamedTemporaryFile(delete=False,suffix=".pdf") as Temp_file:
            Temp_file.write(file_upload.read())
            path=Temp_file.name

        csv_file=CSVLoader(path).load()
        return csv_file

    except Exception as e:
        return f'error -{e}'

def upload_excel(file_upload):
    try:
        with tempfile.NamedTemporaryFile(delete=False,suffix=".xlsx") as Temp_file:
            Temp_file.write(file_upload.read())
            path=Temp_file.name

        xl_file=UnstructuredExcelLoader(path).load()
        return xl_file

    except Exception as e:
        return f'error -{e}'