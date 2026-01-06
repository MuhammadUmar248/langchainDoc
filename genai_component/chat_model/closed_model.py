from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

chat = ChatGoogleGenerativeAI(model="gemini-flash-latest")

chat_history = [ SystemMessage(content="You are a helpful assistant.") ]


while True:
  user_input = input("User: ")
  chat_history.append(HumanMessage (content=user_input))
  if user_input == "exit":
    break
  result = chat.invoke(chat_history)
  chat_history.append(AIMessage(content= result.content))
  print("AI:", result.content)
  
print(chat_history)


