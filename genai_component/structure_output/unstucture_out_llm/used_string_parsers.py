# This file used string parsers directly with same code as above its easier to read and maintain.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


llm=HuggingFaceEndpoint(model="google/gemma-2-2b-it",
    task="text-generation")


model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(template="write the detail report of. {topic}", input_variables=["topic"])


template2 = PromptTemplate(template="sumerize the 2 lines of the following text. {text}", input_variables=["text"])

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({"topic" :"history of cricket"})

print(result)





