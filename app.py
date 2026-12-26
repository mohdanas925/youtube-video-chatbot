import os

import streamlit as st
from dotenv import load_dotenv

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

api_key = st.secrets.get("GOOGLE_API_KEY") or os.getenv("GOOGLE_API_KEY")

# Page configuration
st.set_page_config(page_title="YouTube Chatbot", page_icon="🎥")

st.title("🎥 YouTube Video Chatbot")
st.write("Enter a YouTube Video ID and ask questions about the video.")

# Session state
if "chain" not in st.session_state:
    st.session_state.chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# Video ID input
video_id = st.text_input("Enter YouTube Video ID")

if st.button("Process Video"):

    if video_id:

        try:
            with st.spinner("Processing video..."):

                # Step 1: Extract transcript
                ytt_api = YouTubeTranscriptApi()
                transcript = ytt_api.fetch(video_id.strip(), languages=["en"])

                transcript_list = transcript.to_raw_data()
                transcript = " ".join(
                    chunk["text"] for chunk in transcript_list
                )

                # Step 2: Split transcript
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.create_documents([transcript])

                # Step 3: Embeddings
                embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                # Step 4: FAISS
                vector_store = FAISS.from_documents(
                    chunks, embeddings
                )

                # Step 5: Retriever
                retriever = vector_store.as_retriever(
                    search_kwargs={"k": 4}
                )

                # Step 6: Gemini LLM
                llm = ChatGoogleGenerativeAI(
                    model="gemini-3.5-flash-lite",
                    google_api_key=api_key
                )

                # Step 7: Prompt
                prompt = PromptTemplate(
                    template="""
                    Answer only using the following context.
                    If the answer is unavailable, say you don't know.

                    Context: {context}

                    Question: {question}
                    """,
                    input_variables=["context", "question"]
                )

                # Step 8: Runnables
                format_docs = RunnableLambda(
                    lambda docs: "\n\n".join(
                        doc.page_content for doc in docs
                    )
                )

                parallel_chain = RunnableParallel({
                    "context": retriever | format_docs,
                    "question": RunnablePassthrough()
                })

                # Step 9: Main chain
                main_chain = (
                    parallel_chain
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                st.session_state.chain = main_chain
                st.session_state.messages = []

            st.success("Video processed successfully!")

        except Exception as e:
            st.error(f"Error: {e}")

    else:
        st.warning("Please enter a YouTube Video ID.")

# Chat interface
if st.session_state.chain:

    st.subheader("Ask Questions")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask something about the video...")

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):

            with st.spinner("Generating answer..."):
                try:
                    answer = st.session_state.chain.invoke(question)
                    st.write(answer)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Error: {e}")