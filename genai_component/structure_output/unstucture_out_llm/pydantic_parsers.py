from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


llm=HuggingFaceEndpoint(model="google/gemma-2-2b-it",
    task="text-generation")


model = ChatHuggingFace(llm=llm)

class person(BaseModel):
    name: str = Field( description="The name of the person")
    age: int = Field(gt=18, description="The age of the person")
    city: str = Field(description="The city of the person TAHT BELONG TO")

parser = PydanticOutputParser(pydantic_object=person)

template = PromptTemplate(template="give the name, age, city of the {random} person. \n {format_instructions}",
  input_variables=["random"],
  partial_variables={"format_instructions": parser.get_format_instructions()},
  )

# method 1 using chains
chain = template | model | parser

result = chain.invoke({"random":"pakistani"})

print (result)


# method 2 without chains

# prompt = template.invoke({"random":"pakistani"})

# result = model.invoke(prompt)

# final = parser.parse(result.content)

# print (final)