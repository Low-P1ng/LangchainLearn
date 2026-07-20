from langchain_community.document_loaders import TextLoader

loader = TextLoader('lecture10Documentloaders/cricket.txt')

docs= loader.load()
print(docs) #list containing our doc at 0th index
print(docs[0]) #our full document (content + metadata)
print(docs[0].page_content) #contents of the document
print(docs[0].metadata) #metadata of the document