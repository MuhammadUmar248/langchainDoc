from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import WebBaseLoader
from dotenv import load_dotenv

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

parser = StrOutputParser()

loader = WebBaseLoader("https://priceoye.pk/laptops/apple/apple-macbook-air-13-mw123-m4-chip")

docs = loader.load()

template = PromptTemplate(template="tell me answer of following. {question} \n through this text {text}", input_variables=["text", "question"])

chain = template | llm | parser

result = chain.invoke({"text": docs[0].page_content, "question": "which bank offer  installment plan"})

print(result)
