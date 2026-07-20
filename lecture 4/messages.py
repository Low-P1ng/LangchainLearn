from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama

model = ChatOllama(model='llama3.2')

messages = [
    SystemMessage(content= 'You are a helpful assistant who answers everything precisely. '),
    HumanMessage(content='Tell me about LangChain. ')
]

res = model.invoke(messages)
messages.append(AIMessage(content=res.content))

print(messages)