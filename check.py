from dotenv import load_dotenv
import os

load_dotenv()
GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")
# print(GOOGLE_API_KEY)
os.environ["GOOGLE_API_KEY"] = "AIzaSyB0B6KicYYKJXzpclXlSaZ0WsBAIWUbSqg"