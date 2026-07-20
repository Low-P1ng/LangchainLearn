from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

loader = DirectoryLoader(
    path='/boooks', #specift the directory in which are present
    glob='*.pdf', #pattern of the files to be loaded in this case load all the pdf files.
    loader_cls = PyPDFLoader # type: ignore #class of the loader to be used to load the specific files
)

docs= loader.load()

