# This file not used string parsers directly. without string parsers how its possible

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()


llm=HuggingFaceEndpoint(model="google/gemma-2-2b-it",
    task="text-generation")


model = ChatHuggingFace(llm=llm)

template1 = PromptTemplate(template="write the detail report of. {topic}", input_variables=["topic"])


template2 = PromptTemplate(template="sumerize the 2 lines of the following text. {text}", input_variables=["text"])


prompt1 = template1.invoke({"topic": "history of pakistan"})

result = model.invoke(prompt1)

prompt2 = template2.invoke({"text":result.content })

result1 = model.invoke(prompt2)
print(result1.content)


