# This file used string parsers directly with same code as above its easier to read and maintain.

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema
from dotenv import load_dotenv

load_dotenv()


llm=HuggingFaceEndpoint(model="google/gemma-2-2b-it",
    task="text-generation")


model = ChatHuggingFace(llm=llm)

schema = [
  ResponseSchema(name="fact_1", description="Fact 1 about the topic "),
  ResponseSchema(name="fact_2", description="Fact 2 about the topic"),
  ResponseSchema(name="fact_3", description="Fact 3 about the topic"),
]

parser = StructuredOutputParser.from_response_schemas(schema)


template1 = PromptTemplate(template="write the 3 facts about. {topic} \n {format_instructions}", input_variables=["topic"],  partial_variables={"format_instructions": parser.get_format_instructions()})

# method 1 using chains

chain = template1 | model | parser 

result = chain.invoke({"topic": "black hole"})

print(result)


# method 2 using direct invoke

# prompt = template1.invoke({"topic": "black hole"})

# result = model.invoke(prompt)

# print(parser.parse(result.content))




