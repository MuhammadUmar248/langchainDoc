# This file import previous chat history and add new one to it using MessagesPlaceholder in LangChain

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


chat_template = ChatPromptTemplate([
  "system: You are a helpful assistant.",
  MessagesPlaceholder(variable_name="chat_history"),
  "human: {query}",
])
chat_history = []

with open("chat_history.txt") as file:
    chat_history.extend(file.readlines())

print(chat_history)

result =  chat_template.invoke({"chat_history": chat_history ,"query": "hello"})

print(result)