from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

from dotenv import load_dotenv

load_dotenv()


loader = DirectoryLoader(
path="pdf_files", glob="*.pdf"  ,
loader_cls=PyPDFLoader
)

docs = loader.lazy_load()

for document in docs :
  print(document.page_content)
