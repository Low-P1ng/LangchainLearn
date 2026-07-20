from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

model = OllamaEmbeddings(model='nomic-embed-text')
# Relevant health & wellness documents
docs = [
    Document(page_content="Regular walking boosts heart health and can reduce symptoms of depression.", metadata={"source": "H1"}),
    Document(page_content="Consuming leafy greens and fruits helps detox the body and improve longevity.", metadata={"source": "H2"}),
    Document(page_content="Deep sleep is crucial for cellular repair and emotional regulation.", metadata={"source": "H3"}),
    Document(page_content="Mindfulness and controlled breathing lower cortisol and improve mental clarity.", metadata={"source": "H4"}),
    Document(page_content="Drinking sufficient water throughout the day helps maintain metabolism and energy.", metadata={"source": "H5"}),
    Document(page_content="The solar energy system in modern homes helps balance electricity demand.", metadata={"source": "I1"}),
    Document(page_content="Python balances readability with power, making it a popular system design language.", metadata={"source": "I2"}),
    Document(page_content="Photosynthesis enables plants to produce energy by converting sunlight.", metadata={"source": "I3"}),
    Document(page_content="The 2022 FIFA World Cup was held in Qatar and drew global energy and excitement.", metadata={"source": "I4"}),
    Document(page_content="Black holes bend spacetime and store immense gravitational energy.", metadata={"source": "I5"}),
]

vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=model
)

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs = {'k':5, "lambda_mult":0.5}
)

mmr = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs = {'k':5}),
    llm = ChatOllama(model='llama3.2')
)

query = "How to improve energy levels and maintain balance."

result1 = retriever.invoke(query)
result2 = mmr.invoke(query)
print(result1[0].page_content,'\n', result1[1].page_content,'\n', result1[2].page_content, '\n', result1[3].page_content,'\n', result1[4].page_content)
print('--------')
print(result2[0].page_content,'\n', result2[1].page_content,'\n', result2[2].page_content,'\n', result2[3].page_content,'\n', result2[4].page_content)