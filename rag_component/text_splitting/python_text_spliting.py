from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

text = """
class Person:
    # Constructor (runs when we create an object)
    def __init__(self, name, age):
        self.name = name
        self.age = age

    # Method (function inside class)
    def greet(self):
        return f"Hello, my name is {self.name} and I am {self.age} years old."
"""

splitter = RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON,chunk_size=200, chunk_overlap=0)

result = splitter.split_text(text)

print(len(result))

print(result[0])
