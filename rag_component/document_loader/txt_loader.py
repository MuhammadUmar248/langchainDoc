# In your txt_loader.py
from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")


loader = TextLoader("simple.txt")

template = PromptTemplate(template="write the detail report of. {poem}", input_variables=["poem"])

parser = StrOutputParser()

docs = loader.load()


chain = template | llm | parser

result = chain.invoke({"poem": docs[0].page_content})

print(result)