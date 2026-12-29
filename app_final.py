import os

import streamlit as st
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to .env or Streamlit Secrets.")
    st.stop()

st.title("YouTube Chatbot")
video_ID = st.text_input("Video ID (the part after v= in the link)")
question = st.text_input("Your question")
pasted = st.text_area("Paste the transcript here (only if YouTube blocks the app)")

ask = st.button("Ask")
summarize = st.button("Summarize full video")

if ask or summarize:
    if not (video_ID or pasted.strip()) or (ask and not question):
        st.warning("Enter a video ID or paste a transcript, and a question if you click Ask.")
        st.stop()

    text = pasted.strip()
    if not text:
        try:
            transcript_T = YouTubeTranscriptApi().fetch(video_ID.strip(), languages=["en"])
            for chunk in transcript_T:
                text = text + chunk.text + " "
        except Exception as e:
            st.error(f"Could not fetch the transcript. Paste it in the box instead. Details: {e}")
            st.stop()

    st.text_area("Full transcript", value=text, height=300)

    if summarize:
        summary_prompt = PromptTemplate.from_template(
            "Summarize this video transcript with its main points:\n\n{text}"
        )
        summary_chain = (
            summary_prompt
            | ChatGoogleGenerativeAI(model="gemini-3.5-flash")
            | StrOutputParser()
        )
        with st.spinner("Summarizing..."):
            try:
                st.write(summary_chain.invoke({"text": text}))
            except Exception as e:
                st.error(f"Something went wrong: {e}")
        st.stop()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([text])

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    def joining_retrieved_doc(docs):
        text = ""
        for doc in docs:
            text = text + doc.page_content + "\n\n"
        return text

    parallel_chain = RunnableParallel(
        question=RunnablePassthrough(),
        context=retriever | RunnableLambda(joining_retrieved_doc),
    )

    prompt = PromptTemplate(
        template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
        input_variables=["context", "question"],
    )
    model = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
    parser = StrOutputParser()

    main_chain = parallel_chain | prompt | model | parser

    with st.spinner("Thinking..."):
        try:
            result = main_chain.invoke(question)
            st.write(result)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
