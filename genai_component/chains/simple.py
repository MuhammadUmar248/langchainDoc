from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

prompt = PromptTemplate(template="write the 1 intersting facts of. {topic}", input_variables=["topic"])

parser = StrOutputParser()

chain = prompt | llm | parser

result = chain.invoke({"topic": "cricket"})

print(result)
