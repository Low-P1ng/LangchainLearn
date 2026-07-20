from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

model = ChatOllama(model='llama3.2')
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template='Tell me a joke about {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Explain the joke. {joke}',
    input_variables=['joke']
)

jokechain = RunnableSequence(prompt1,model,parser)
explanationchain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation': RunnableSequence(prompt1,model,parser,prompt2,model,parser)
})
chain = RunnableSequence( jokechain, explanationchain ) #final output hi print hogi
print(chain.invoke({'topic':'AI'}))