from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="openai/gpt-oss-20b",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

st.header("Learning LangChain")

prompt = st.text_input("Enter prompt")

if st.button("Answer") and prompt:
    result = model.invoke(prompt)
    st.write(result.content)