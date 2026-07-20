from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

text = ""

loader = PyPDFLoader('sample.pdf')
docs = loader.load()
for x in docs:
    text += x.page_content

text_splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    separator = ''
)

# if i want to use text spplitter only
# result = text_splitter.split_text(text)
# print(result)


#if i use document splitter
result = text_splitter.split_documents(docs)
print(len(result))