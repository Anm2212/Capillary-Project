import os
import streamlit as st
from dotenv import load_dotenv
from pathlib import Path

from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import OpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# -------------------------------------------------------------------
# 1️⃣ Load API key
# -------------------------------------------------------------------
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("❌ Please add your OpenAI API key to a .env file.")
    st.stop()

# -------------------------------------------------------------------
# 2️⃣ Streamlit Page setup
# -------------------------------------------------------------------
st.set_page_config(page_title="CapillaryTech Chatbot", page_icon="💬")
st.title("💬 CapillaryTech Documentation Chatbot")
st.write("Ask me anything about CapillaryTech documentation!")

# -------------------------------------------------------------------
# 3️⃣ Load or create FAISS vectorstore
# -------------------------------------------------------------------
os.makedirs("data", exist_ok=True)
os.makedirs("vectorstore", exist_ok=True)

DOC_PATH = "data/capillary_docs.txt"
INDEX_PATH = "vectorstore/capillary_index"

if not os.path.exists(DOC_PATH):
    st.error("❌ Documentation not found! Run scrape_docs.py first.")
    st.stop()

if os.path.exists(INDEX_PATH + ".faiss"):
    # Load existing FAISS index
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vector_store = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
    st.success("✅ Loaded saved FAISS index.")
else:
    # Create new FAISS index
    with open(DOC_PATH, "r", encoding="utf-8") as f:
        data = f.read()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = splitter.create_documents([data])

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vector_store = FAISS.from_documents(docs, embeddings)
    vector_store.save_local(INDEX_PATH)
    st.success("✅ Created and saved new FAISS index.")

# -------------------------------------------------------------------
# 4️⃣ Create the conversational chain
# -------------------------------------------------------------------
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
qa_chain = ConversationalRetrievalChain.from_llm(
    llm=OpenAI(temperature=0.3, openai_api_key=OPENAI_API_KEY),
    retriever=vector_store.as_retriever(),
    memory=memory,
)

# -------------------------------------------------------------------
# 5️⃣ Streamlit Chat Interface
# -------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

user_input = st.chat_input("Type your question here...")

if user_input:
    with st.spinner("Thinking..."):
        response = qa_chain({"question": user_input})
        answer = response["answer"]
        st.session_state.chat_history.append((user_input, answer))

for user_msg, bot_msg in st.session_state.chat_history:
    st.chat_message("user").markdown(user_msg)
    st.chat_message("assistant").markdown(bot_msg)
