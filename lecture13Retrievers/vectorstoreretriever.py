from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

model = OllamaEmbeddings(model='nomic-embed-text')

documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

from langchain_chroma import Chroma

vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=model,
    collection_name="my_collection",
    persist_directory="./chroma_db",
)

retriever = vectorstore.as_retriever(search_kwargs={'k':2})

query = 'what is chroma used for?'

result = retriever.invoke(query)
print(result[0].page_content)

