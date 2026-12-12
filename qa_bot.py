"""QA Bot: Gen AI Application with RAG and LangChain.

Final project for the IBM course "Project: Generative AI
Applications with RAG and LangChain", built for Quest Analytics.

Pipeline (the six core RAG components):
1. Document loading      - PyPDFLoader loads the PDF.
2. Text splitting        - RecursiveCharacterTextSplitter chunks it.
3. Embedding             - watsonx_embedding() provides the model.
4. Vector storage        - Chroma stores the chunk embeddings.
5. Retrieval             - vectordb.as_retriever() fetches chunks.
6. User interface        - Gradio lets the user ask questions.

The RetrievalQA chain answers each question with an LLM, using the
retrieved chunks as context.

When watsonx.ai credentials are present in the environment
(WATSONX_APIKEY and WATSONX_PROJECT_ID), the real watsonx embedding
model and LLM are used. Without them, a local embedding model and a
local extractive LLM are used so the application still runs and can
be tested anywhere.
"""

import hashlib
import math
import os
import re
from collections import Counter
from typing import Any, List, Optional

import gradio as gr
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.llms import LLM
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # LangChain >= 0.3 keeps chains in langchain_classic / langchain
    from langchain_classic.chains import RetrievalQA
except ImportError:  # pragma: no cover
    from langchain.chains import RetrievalQA


# ----------------------------------------------------------------------
# Embedding model
# ----------------------------------------------------------------------
class LocalEmbeddings(Embeddings):
    """Small local embedding model (hashed word vectors).

    Used only when watsonx.ai credentials are not available. It maps
    text to a fixed-size normalised vector so Chroma can store the
    chunks and run similarity search over them.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dimension
        words = re.findall(r"[a-z0-9]+", text.lower())
        for word, count in Counter(words).items():
            index = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension
            vector[index] += 1.0 + math.log(count)
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)


def watsonx_embedding():
    """Return the embedding model used to embed the document chunks.

    In the IBM lab this returns a WatsonxEmbeddings model
    (ibm/slate-125m-english-rtrvr-v2). Chroma needs this model when the
    vector database is created so it can convert every chunk - and
    later every question - into vectors with the same model, which
    is what makes similarity search possible.
    """
    api_key = os.getenv("WATSONX_APIKEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    if api_key and project_id:
        from ibm_watsonx_ai.foundation_models.utils.enums import EmbeddingTypes
        from langchain_ibm import WatsonxEmbeddings

        return WatsonxEmbeddings(
            model_id="ibm/slate-125m-english-rtrvr-v2",
            url="https://us-south.ml.cloud.ibm.com",
            apikey=api_key,
            project_id=project_id,
        )
    return LocalEmbeddings()


# ----------------------------------------------------------------------
# LLM
# ----------------------------------------------------------------------
class LocalExtractiveLLM(LLM):
    """Local LLM stand-in used without watsonx.ai credentials.

    RetrievalQA stuffs the retrieved chunks into the prompt. This
    model reads that context and returns the sentences that best
    answer the question, so the full RAG pipeline can be tested.
    """

    @property
    def _llm_type(self) -> str:
        return "local-extractive"

    def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs: Any) -> str:
        question_match = re.search(r"Question:\s*(.+)", prompt, re.DOTALL)
        question = question_match.group(1).strip() if question_match else ""
        context = prompt.split("Question:")[0]
        sentences = re.split(r"(?<=[.!?])\s+", context.replace("\n", " "))
        stop_words = {
            "the", "a", "an", "is", "are", "what", "who", "when", "where",
            "why", "how", "does", "do", "did", "in", "on", "of", "to",
            "and", "or", "for", "with", "about", "this", "that", "it",
        }
        keywords = {
            word for word in re.findall(r"[a-z0-9]+", question.lower())
            if word not in stop_words
        }
        scored = []
        for sentence in sentences:
            clean = sentence.strip()
            if len(clean) < 25 or "Use the following pieces" in clean or "don't know" in clean:
                continue
            words = set(re.findall(r"[a-z0-9]+", clean.lower()))
            scored.append((len(keywords & words), clean))
        scored.sort(key=lambda item: item[0], reverse=True)
        best = [sentence for score, sentence in scored[:2] if score > 0]
        if not best:
            return "I don't know based on the loaded document."
        return " ".join(best)


def get_llm():
    """Return the LLM that generates answers in the QA bot pipeline.

    In the IBM lab this initialises a watsonx.ai foundation model
    (for example meta-llama/llama-3-3-70b-instruct) with generation
    parameters. RetrievalQA passes the retrieved document chunks and
    the user's question to this LLM, and the LLM writes the answer.
    """
    api_key = os.getenv("WATSONX_APIKEY")
    project_id = os.getenv("WATSONX_PROJECT_ID")
    if api_key and project_id:
        from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
        from langchain_ibm import WatsonxLLM

        return WatsonxLLM(
            model_id="meta-llama/llama-3-3-70b-instruct",
            url="https://us-south.ml.cloud.ibm.com",
            apikey=api_key,
            project_id=project_id,
            params={
                GenParams.DECODING_METHOD: "greedy",
                GenParams.MAX_NEW_TOKENS: 512,
                GenParams.TEMPERATURE: 0,
            },
        )
    return LocalExtractiveLLM()


# ----------------------------------------------------------------------
# RAG pipeline
# ----------------------------------------------------------------------
def build_qa_chain(file_path: str) -> RetrievalQA:
    """Build the RetrievalQA chain for one loaded PDF document."""
    # 1. Load the PDF document with LangChain's PyPDFLoader.
    documents = PyPDFLoader(file_path).load()

    # 2. Split the loaded pages into smaller chunks. A splitter is
    #    required because whole pages are too large for the embedding
    #    model and the LLM context, and small chunks are retrieved
    #    much more precisely.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)

    # 3 + 4. Embed the chunks and store them in a Chroma vector
    #        database. Passing the embedding model here is the step
    #        that makes similarity-search retrieval possible.
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=watsonx_embedding(),
    )

    # 5. Convert the vector database into a retriever.
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # 6. RetrievalQA performs question answering with RAG: it
    #    retrieves the relevant chunks and gives them to the LLM.
    return RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=False,
    )


def answer_question(file, question: str) -> str:
    """Answer a user question from the uploaded PDF document."""
    if file is None:
        return "Please upload a PDF document first."
    if not question or not question.strip():
        return "Please enter a question."
    file_path = file.name if hasattr(file, "name") else str(file)
    qa_chain = build_qa_chain(file_path)
    response = qa_chain.invoke({"query": question})
    return response["result"]


# ----------------------------------------------------------------------
# Gradio user interface
# ----------------------------------------------------------------------
def create_interface() -> gr.Blocks:
    """Create the Gradio interface the user interacts with."""
    with gr.Blocks(title="QA Bot") as interface:
        gr.Markdown("# QA Bot - Ask Questions From Your Document")
        gr.Markdown(
            "Upload a PDF research document, type a question, and the "
            "RAG assistant will retrieve the relevant passages and "
            "answer from the document."
        )
        pdf_input = gr.File(label="Upload PDF Document", file_types=[".pdf"])
        question_input = gr.Textbox(
            label="Your Question",
            placeholder="What is this document about?",
        )
        answer_output = gr.Textbox(label="Answer", lines=5)
        submit_button = gr.Button("Ask", variant="primary")
        submit_button.click(
            fn=answer_question,
            inputs=[pdf_input, question_input],
            outputs=answer_output,
        )
    return interface


if __name__ == "__main__":
    create_interface().launch(server_name="0.0.0.0", server_port=7860)
