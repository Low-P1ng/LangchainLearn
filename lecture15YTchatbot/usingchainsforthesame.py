from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from youtube_transcript_api import YouTubeTranscriptApi

chatmodel = ChatOllama(model='llama3.2')
embeddingmodel = OllamaEmbeddings(model='nomic-embed-text')
parser = StrOutputParser()

id = '9QXCkMTbrSk'
ytapi = YouTubeTranscriptApi()
transcript = ytapi.fetch(id)

text = ' '.join([x.text for x in transcript])

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 100
)
chunks = text_splitter.create_documents([text])

vectorestore = Chroma.from_documents(chunks, embeddingmodel)
retriever = vectorestore.as_retriever(
    search_type='mmr',
    search_kwargs = {'k':5, 'lambda_mult':0.5}
)

def contextfunc(retrieveddocs):
    context = '\n'.join([x.page_content for x in retrieveddocs])
    return context


while True:
    query = input('You: ')
    if query == 'exit':
        break
    
    parallelchain = RunnableParallel({
        'context': retriever | RunnableLambda(contextfunc),
        'query': RunnablePassthrough()
    })
    
    prompt = PromptTemplate(
        template="""
        Youlare a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.
        {context}
        Question:{query}""",
        input_variables=["context", "query"]
    )
    
    chain = parallelchain | prompt | chatmodel | parser
    result = chain.invoke(query)
    print(result)