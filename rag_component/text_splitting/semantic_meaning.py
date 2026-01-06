from langchain_text_splitters import s
from langchain_google_genai.embeddings import ChatGoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

text_splitter = SemanticChunker(
    ChatGoogleGenerativeAIEmbeddings(),
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)
 
sample = """
Artificial intelligence (AI) is rapidly transforming industries across the globe, from healthcare and education to finance and transportation. Machine learning algorithms now assist doctors in diagnosing diseases more accurately and help companies predict customer behavior with incredible precision. As AI continues to evolve, ethical considerations such as data privacy, algorithmic bias, and accountability have become central to discussions about its future use in society.

Meanwhile, the field of marine biology focuses on studying life beneath the oceans, exploring the complex ecosystems that sustain countless species. Scientists use advanced underwater drones and sensors to monitor coral reefs, track whale migrations, and analyze the effects of climate change on marine habitats. Protecting ocean biodiversity is now more important than ever, as rising sea temperatures and pollution threaten the delicate balance of marine life.
"""

docs = text_splitter.create_documents([sample])
print(len(docs))
print(f"Total semantic chunks: {len(docs)}\n")
for i, doc in enumerate(docs, 1):
    print(f"Chunk {i}:\n{doc.page_content}\n{'-'*80}\n")