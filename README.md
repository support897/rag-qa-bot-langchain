# QA Bot — Gen AI Application with RAG and LangChain

Final project for the IBM course **Project: Generative AI Applications with RAG and LangChain**.

Built for **Quest Analytics**, a research organisation that needs to read,
retrieve and answer questions from large volumes of scientific literature.

## The six core RAG components

1. **Document loading** — `PyPDFLoader` loads the uploaded PDF.
2. **Text splitting** — `RecursiveCharacterTextSplitter` (chunk size 1000, overlap 200).
3. **Embedding** — `watsonx_embedding()` returns the watsonx embedding model
   (`ibm/slate-125m-english-rtrvr-v2`) when watsonx.ai credentials are set, and a
   local embedding model otherwise.
4. **Vector storage** — `Chroma.from_documents(chunks, embedding=...)` stores
   the chunk embeddings in a Chroma vector database.
5. **Retrieval** — `vectordb.as_retriever()` converts the vector database
   into a retriever for similarity search.
6. **User interface** — a Gradio interface with a PDF file upload, a
   question textbox, an answer textbox and an Ask button.

`RetrievalQA.from_chain_type(llm=get_llm(), chain_type="stuff",
retriever=retriever)` performs the question answering: it retrieves the
relevant chunks and passes them with the question to the LLM returned by
`get_llm()` (a watsonx.ai foundation model when credentials are set).

## How to run

```bash
pip install -r requirements.txt
python qa_bot.py
```

Then open http://localhost:7860/, upload a PDF, type a question and click **Ask**.
