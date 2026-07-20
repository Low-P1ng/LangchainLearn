from langchain_ollama import ChatOllama
# from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel #changed import from langchain.schema.runnables

model = ChatOllama(model='llama3.2')
# model2 = ChatOpenAI()

prompt1 = PromptTemplate(
    template='Generate a simple and short notes/summary on the following text. \n {text}.',
    input_variables=['text']
)

prompt2 = PromptTemplate(
    template='Generate a 5 question quiz on the following text. \n {text}.',
    input_variables=['text']
)

prompt3 = PromptTemplate(
    template='Merge the following notes and quiz in a single document. \n {notes} \n {quiz}.',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({ #even if we just pass the dictionary lcel will automatically convert it to runnable parallel
    'notes': prompt1 | model | parser,
    'quiz': prompt2 | model | parser #ideally we will use another model like gpt, claude etc but i dont have credits
})

merge_chain = prompt3 | model | parser

chain = parallel_chain | merge_chain

text = 'Large Language Models (LLMs) are deep learning models trained on massive text datasets. They can perform tasks such as summarization, translation, question answering, and code generation. LangChain helps developers build LLM-powered applications by combining prompts, models, and tools.'

res = chain.invoke({'text':text})
print(res)
print(chain.get_graph().draw_ascii())
