from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="zai-org/GLM-5.2",
    task="text-generation",
    max_new_tokens=1024,
    temperature=0.7,
)

model = ChatHuggingFace(llm=llm)

st.header('LearningLangchian')

style = st.selectbox("Select poem style", ['Medievel','Modern','shakespeare'])
length = st.selectbox("Select length", ['3 lines', '5 lines', '10 lines'])
rhyming_scheme = st.selectbox('Select rhyming Scheme', ['Alternate rhyme', 'Ballade', 'Coupelled rhyme'])

template = PromptTemplate(
    template="""
Write a {length} poem about rain.

Style: {style}
Rhyming scheme: {rhyming_scheme}

Output requirements:
- Return only the final poem.
- Do not explain your reasoning.
- Do not include analysis, planning, or thinking.
- Do not use markdown.
""",
    input_variables=["style", "length", "rhyming_scheme"],
)

if st.button("Answer"):
    st.write("Generating...")
    chain = template | model
    result = chain.invoke({'style': style,'length':length,'rhyming_scheme':rhyming_scheme})
    st.write(result.content)