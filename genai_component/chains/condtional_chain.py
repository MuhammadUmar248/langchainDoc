from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

llm1 = ChatGoogleGenerativeAI(model="gemini-flash-latest")

parse = StrOutputParser()

class feedback(BaseModel):
  sentiment: Literal["positive", "negative"] = Field(description="give the feedback of the sentiment")


parser2 = PydanticOutputParser(pydantic_object=feedback)


template1 = PromptTemplate(template="classify the sentiment of the following feedback text into positive or negative  \n {feedback} \n {format_instructions}", input_variables=["feedback"],
  partial_variables={"format_instructions": parser2.get_format_instructions()})


classifier = template1 | llm1 | parser2

prompt2 = PromptTemplate(template="write the apporpriate respone to this positive feedback \n   {feedback}", input_variables=["feedback"])


prompt3 = PromptTemplate(template="write the apporpriate respone to this neagative feedback \n   {feedback}", input_variables=["feedback"])

branch_chain = RunnableBranch(
    (
        lambda x: x.sentiment == "positive",
        prompt2 | llm1 | parse,
    ),
    (
        lambda x: x.sentiment == "negative",
        prompt3 | llm1 | parse,
    ),
    RunnableLambda(lambda x: "Could not find sentiment"),
)



chain = classifier | branch_chain

result = chain.invoke({"feedback":"this is beautiful phone"})

print(result)

chain.get_graph().print_ascii()