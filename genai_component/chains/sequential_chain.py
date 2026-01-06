from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

prompt1 = PromptTemplate(template="write the detail report of. {topic}", input_variables=["topic"])
prompt2 = PromptTemplate(template="write the 3 important points about the following. {text}", input_variables=["text"])

parser = StrOutputParser()

chain = prompt1 | llm | parser | prompt2 | llm | parser

result = chain.invoke({"topic": "unemployment in pakistan"})

print(result)

