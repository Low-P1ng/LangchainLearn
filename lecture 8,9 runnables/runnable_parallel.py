from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

model = ChatOllama(model='llama3.2')
parser = StrOutputParser()

prompt1= PromptTemplate(
    template = 'Make me a caption for instagram post for {topic}',
    input_variables=['topic']
)

prompt2= PromptTemplate(
    template = 'Make me a caption for LinkedIn post for {topic}',
    input_variables=['topic']
)

chain = RunnableParallel({                              #lanchain automatically converts a dictionary into runnable parallel so i dont even need to use the function.
    'ig':RunnableSequence(prompt1, model, parser),
    'LinkedIn':RunnableSequence(prompt2,model,parser)
})

print(chain.invoke({'topic':'AI'}))
# print(chain.invoke({'topic':'AI'})['ig'])
# print(chain.invoke({'topic':'AI'})['LinkedIn'])