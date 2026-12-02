import streamlit as st

from rag import (
    extract_text,
    split_text,
    create_vectorstore,
    retrieve_context,
    generate_answer
)

st.set_page_config(
    page_title="Basic RAG Chatbot",
    page_icon="🤖"
)

st.title("🤖 PDF RAG Chatbot")

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

if uploaded_file:

    if st.button("Process Document"):

        with st.spinner("Processing PDF..."):

            text = extract_text(uploaded_file)

            chunks = split_text(text)

            st.session_state.vectorstore = (
                create_vectorstore(chunks)
            )

        st.success("Document processed successfully!")

if "vectorstore" in st.session_state:

    question = st.text_input(
        "Ask a question about your PDF"
    )

    if st.button("Get Answer") and question:

        with st.spinner("Generating answer..."):

            context = retrieve_context(
                st.session_state.vectorstore,
                question
            )

            answer = generate_answer(
                context,
                question
            )

        st.subheader("Answer")
        st.write(answer)

        with st.expander("Retrieved Context"):
            st.write(context)