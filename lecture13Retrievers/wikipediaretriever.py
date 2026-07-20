from langchain_community.retrievers import WikipediaRetriever

retriever = WikipediaRetriever(top_k_results=2, lang='en') # type: ignore

query = 'what religion is considered the oldest religion in the world.'

doc= retriever.invoke(query)

print(doc[0])