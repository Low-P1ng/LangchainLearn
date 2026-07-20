from typing import Literal

from pydantic import BaseModel, Field

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda


model = ChatOllama(model="llama3.2")
parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Sentiment of the feedback"
    )

structured_model = model.with_structured_output(Feedback)


classifier_prompt = PromptTemplate(
    template="""
Classify the sentiment of the following text.

Text:
{text}
""",
    input_variables=["text"],
)

positive_prompt = PromptTemplate(
    template=""" Write an appropriate response to this positive feedback. Write as if you are speaking on behalf of the company. Feedback: {text} """,
    input_variables=["text"]
)

negative_prompt = PromptTemplate(
    template="""
Write an appropriate response to this negative feedback. Write as if you are speaking on behalf of the company. Feedback: {text}""",
    input_variables=["text"]
)

classifier = classifier_prompt | structured_model

positive_chain = positive_prompt | model | parser
negative_chain = negative_prompt | model | parser

branch = RunnableBranch(
    (lambda x: x.sentiment == 'positive', positive_chain),  # pyright: ignore[reportAttributeAccessIssue]
    (lambda x: x.sentiment == 'negative', negative_chain), # pyright: ignore[reportAttributeAccessIssue]
    RunnableLambda(lambda x:'no sentiment found')
)

chain = classifier | branch # pyright: ignore[reportOperatorIssue]
text = "what a great smartphone if i could i wouldve it."
result = chain.invoke(
    {
        "text": text
    }
)

print(result)