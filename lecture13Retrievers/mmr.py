from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
from langchain_chroma import Chroma

model = OllamaEmbeddings(model='nomic-embed-text')
docs = [
    Document(page_content="LangChain makes it easy to work with LLMs."),
    Document(page_content="LangChain is used to build LLM based applications."),
    Document(page_content="Chroma is used to store and search document embeddings."),
    Document(page_content="Embeddings are vector representations of text."),
    Document(page_content="MMR helps you get diverse results when doing similarity search."),
    Document(page_content="LangChain supports Chroma, FAISS, Pinecone, and more."),
]

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs = {'k':2, "lambda_mult":0.5}
)

query = "what is langchain."

result = retriever.invoke(query)
print(result[0].page_content,'\n', result[1].page_content)