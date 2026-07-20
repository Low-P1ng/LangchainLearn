from langchain_core.prompts import ChatPromptTemplate

chat_template = ChatPromptTemplate([
    ('system', 'you are a helpful {domain} expert.'),
    ('human', 'explain about {topic}.')
])

prompt = chat_template.invoke({'domain': 'cricket', 'topic':'googly'})
print(prompt)