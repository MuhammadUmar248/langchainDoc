# In your txt_loader.py
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")


loader = PyPDFLoader("UseCaseexamples.pdf")

docs = loader.load()

print(len(docs))
print(docs[1].metadata)
print(docs[2].page_content)