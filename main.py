from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv


# Step 1: Document Ingestion
video_id = "Gfr50f6ZBvo"
ytt_api = YouTubeTranscriptApi()

transcript = ytt_api.fetch(
    video_id,
    languages=["en"]
)

transcript_list = transcript.to_raw_data()

transcript = " ".join(chunk["text"] for chunk in transcript_list)

#print(transcript)


# Step 2: Text Splitting

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.create_documents([transcript])
# print(len(chunks))
# print(chunks[2])


# Step 3: Embedding Generation
load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Storing in vectors
vector_store = FAISS.from_documents(chunks, embeddings)

# print(vector_store.index_to_docstore_id)

# print(vector_store.get_by_ids(['b441cd08-017e-4226-9e40-ca3c445110e1']))


retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

result = retriever.invoke('What is deepmind?')
# print(result)


# Step 5: Augmentation
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

prompt = PromptTemplate(
    template="""
        You are a helpful assistant.
        Answer only from the provided transcript context.
        If the context is insufficient, just say you don't know.

        {context}
        Question: {question}
""",
    input_variables=['context', 'question']
)

question = "is the topic of nuclear fusion discussed in this video? if yes then what was discussed"

retrieved_docs = retriever.invoke(question)
# print(retrieved_docs)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
# print(context_text)


final_prompt = prompt.invoke({"context": context_text, "question": question})

print(final_prompt)

# Generation
answer = llm.invoke(final_prompt)
print(answer.content)