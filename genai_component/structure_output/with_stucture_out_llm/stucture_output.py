from langchain_google_genai import ChatGoogleGenerativeAI
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

chat = ChatGoogleGenerativeAI(model="gemini-flash-latest")

class ChatMessage(TypedDict):
  ChatMessage: str
  sentiment: str  
  category: str

StuctureOutput = chat.with_structured_output(ChatMessage)


result = StuctureOutput.invoke(" I would like to know the price of your premium plan.")
print(result)


