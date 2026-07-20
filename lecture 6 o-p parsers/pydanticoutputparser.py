from langchain_ollama import ChatOllama
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field
from typing import Annotated, Optional

model = ChatOllama(model='llama3.2')

class core(BaseModel):
    fact1: Annotated[str, "Tell fact1 about blackhole."]
    fact2: Annotated[str, "Tell fact2 about blackhole."] 
    fact3: Annotated[str, "Tell fact3 about blackhole."]
    Age: Optional[str] = Field(description="What will be the approximate age of the oldest Black hole", default=None)
    
parser = PydanticOutputParser(pydantic_object = core)

template = PromptTemplate(
    template="""
Answer the following question.

{partial_variable}

Return ONLY the JSON object.
Do NOT return the schema.
Do NOT explain anything.

Question:
Give me 3 interesting facts about black holes and estimate the age of the oldest known black hole.
""",
    input_variables=[],
    partial_variables={
        "partial_variable": parser.get_format_instructions()
    },
)

chain = template | model | parser

print(chain.invoke({}))