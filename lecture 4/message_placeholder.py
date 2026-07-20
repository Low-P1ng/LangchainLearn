from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

#make template
agent_template = ChatPromptTemplate([('system', 'You are a helpful customer support agent.'),
                                     MessagesPlaceholder(variable_name='chat_history'),
                                    ('human', '{query}')])

#load history
chat_history = []
with open('chat_history.txt') as f:
    chat_history.extend(f.readlines())
    
#create prompts
res = agent_template.invoke({'chat_history':chat_history, 'query':'where is my refund'})
print(res)