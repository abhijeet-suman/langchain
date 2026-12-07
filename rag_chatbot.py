import os
os.environ["HF_HOME"] = r"D:\playground\LangChain\huggingface_cache"

import pypdf
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.load import loads
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=.2, max_tokens=1000)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

pdfs =["1605.07146.pdf", "1707.01629.pdf", "1707.06484.pdf"]


def load_pdf_pages(file_path: str) -> list[Document]:
    reader = pypdf.PdfReader(file_path)
    return [
        Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_path, "page": i},
        )
        for i, page in enumerate(reader.pages)
    ]

docs = []
for pdf in pdfs:
    docs.extend(load_pdf_pages(pdf))

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)

chunks = splitter.split_documents(docs)

print("\nno. of chuncks : ",len(chunks))

vectorstore = FAISS.from_documents(chunks, embeddings)

#print(vectorstore.index_to_docstore_id)

retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k":4}),
    llm=model
)


prompt = PromptTemplate(
    template = """
            you are a helpful and very opimistic assisstant.
            Rules:
            1. Answer only using the provided context.
            2. If the context is insufficient, say "I don't know based on the provided documents."
            3. Do not generate HTML or XML tags.
            4. Do not use tags such as <ul>, <li>, <div>, or <p>.
            5. Use clean Markdown formatting.
            6. Use bullet points and headings when appropriate.

            Context:
            {context}

            Question:
            {query}

            Answer:
""",
    input_variables= ["context","query"]
)

def format_doc (retrieved_doc):
    content_text = "\n\n".join(doc.page_content for doc in retrieved_doc)
    return content_text

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "context" : retriever | RunnableLambda(format_doc) ,
    "query" : RunnablePassthrough()
})

main_chain = parallel_chain | prompt | model | parser

query = input("Enter your question : ")

while query.lower() != "exit":
    results = main_chain.invoke({"query": query})
    print("\n\nAnswer : ",results)
    print("\n\n")
    query = input("Enter your question : ")
