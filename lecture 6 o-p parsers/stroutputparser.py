from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

model = ChatOllama(model='llama3.2')

template = PromptTemplate(
    template="""Write me a small essay on {topic}.""",
    input_variables= ['topic']
)

template2 = PromptTemplate(
    template="""Write a 3 line summary on following text. \n {text}.""",
    input_variables= ['text']
)
parser = StrOutputParser()
topic = 'black hole'

chain = (template | model | parser | template2 | model | parser) # pyright: ignore[reportOperatorIssue]

print(chain.invoke({'topic':topic}))

