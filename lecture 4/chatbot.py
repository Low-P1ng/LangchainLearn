from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages import BaseMessage
from typing import List
model = ChatOllama(model='llama3.2')
chat_history: List[BaseMessage] = [SystemMessage(content='You are a helful assistant who answers everything concisely not more than 3 lines.')]
while True:
    user_input = input('You: ')
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'exit':
        break
    res = model.invoke(chat_history)
    chat_history.append(AIMessage(content=res.content))
    print('Ai: ',res.content)