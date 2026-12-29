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

# Reads GOOGLE_API_KEY from .env (on Streamlit Cloud it comes from Secrets)
load_dotenv()
if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY is missing. Add it to .env or Streamlit Secrets.")
    st.stop()

# The screen: two input boxes and a button
st.title("YouTube Chatbot")
video_ID = st.text_input("Video ID (the part after v= in the link)")
question = st.text_input("Your question")
pasted = st.text_area("Paste the transcript here (only if YouTube blocks the app)")

# Everything below runs only when the button is clicked
ask = st.button("Ask")
summarize = st.button("Summarize full video")

if ask or summarize:
    if not (video_ID or pasted.strip()) or (ask and not question):
        st.warning("Enter a video ID or paste a transcript, and a question if you click Ask.")
        st.stop()

    # Step 1: use the pasted transcript if there is one, otherwise fetch it
    text = pasted.strip()
    if not text:
        try:
            transcript_T = YouTubeTranscriptApi().fetch(video_ID.strip(), languages=["en"])
            for chunk in transcript_T:
                text = text + chunk.text + " "
        except Exception as e:
            st.error(f"Could not fetch the transcript. Paste it in the box instead. Details: {e}")
            st.stop()

    # Show the full transcript in a scrollable box
    st.text_area("Full transcript", value=text, height=300)

    # Summary: send the WHOLE text to the model (no chunks, no retriever)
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

    # Step 2: cut the long text into smaller overlapping chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([text])

    # Step 3: turn the chunks into embeddings and keep them in FAISS
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    # Step 4: the retriever finds the 5 chunks closest to the question
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})

    # Step 5: join those 5 chunks into one context
    def joining_retrieved_doc(docs):
        text = ""
        for doc in docs:
            text = text + doc.page_content + "\n\n"
        return text

    # Step 6: prepare the question and the context side by side
    parallel_chain = RunnableParallel(
        question=RunnablePassthrough(),
        context=retriever | RunnableLambda(joining_retrieved_doc),
    )

    # Step 7: the instructions, the model and the parser (gives plain text)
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

    # Step 8: connect everything and run it
    main_chain = parallel_chain | prompt | model | parser

    with st.spinner("Thinking..."):
        try:
            result = main_chain.invoke(question)
            st.write(result)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
