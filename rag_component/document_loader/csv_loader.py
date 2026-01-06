from langchain_community.document_loaders.csv_loader import CSVLoader

loader = CSVLoader(file_path ="MOCK_DATA.csv")

docs = loader.load()

print(len(docs))
print(docs[78].page_content)
print(type(docs))

