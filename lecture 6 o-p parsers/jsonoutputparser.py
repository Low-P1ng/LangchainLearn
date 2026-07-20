from langchain_ollama import ChatOllama
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
model = ChatOllama(model=('llama3.2'))

parse = JsonOutputParser()

template = PromptTemplate(template="""{partial_variable} \n Tell me three facts about black hole.""",
                          input_variables=[], partial_variables= {'partial_variable':parse.get_format_instructions()})

chain = template | model | parse
res = chain.invoke({})
print(res)
# might raise error because llama aint that capable and might add smth like 'hey here the summary'.
