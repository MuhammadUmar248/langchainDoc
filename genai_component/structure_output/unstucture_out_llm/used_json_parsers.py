# This file used string parsers directly with same code as above its easier to read and maintain.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()


llm=HuggingFaceEndpoint(model="google/gemma-2-2b-it",
    task="text-generation")


model = ChatHuggingFace(llm=llm)

parser = JsonOutputParser()

template1 = PromptTemplate(template="give the name, age, city of the random person. \n {format_instructions}", 
input_variables=[], 
partial_variables={"format_instructions": parser.get_format_instructions()})

# method 1 using chains

# chain = template1 | model | parser 

# result = chain.invoke({})

# print(result)


# method 2 using direct calls

prompt = template1.format()

result = model.invoke(prompt)

final = parser.parse(result.content)
print(final)





