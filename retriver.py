import os
os.environ["HF_HOME"] = r"D:\playground\LangChain\huggingface_cache"

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma, FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.load import loads
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=.2, max_tokens=1000)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents=[
    Document(page_content="Paris is the capital of France and is known for its rich history, culture, and landmarks such as the Eiffel Tower and the Louvre Museum.", metadata={"source": "Wikipedia"}),
    Document(page_content="The geopolitical situation of Paris is influenced by its role as the capital city's government, its economic significance, and its position within the European Union.", metadata={"source": "Encyclopedia Britannica"}),
    Document(page_content="Paris has been a center for political movements and international diplomacy, hosting numerous summits and conferences.", metadata={"source": "History.com"}),
    Document(page_content="The city faces challenges related to immigration, security, and urban development, which impact its geopolitical landscape.", metadata={"source": "The Guardian"}),
    Document(page_content="Paris is also a hub for international organizations and NGOs, contributing to its geopolitical relevance on the global stage.", metadata={"source": "UNESCO"}),
             ]

vectorstore1 = Chroma.from_documents(documents, embeddings, "my_vectorstore")

retriever1 = vectorstore1.as_retriever(search_type="mmr",search_kwargs={"k":3, "lambda_mult": .5})

query = "paris political situation"

result1 = retriever1.invoke(query)

vectorstore2 = FAISS.from_documents(documents=documents, embedding=embeddings)

retriever2 = MultiQueryRetriever.from_llm(
    retriever=vectorstore2.as_retriever(search_kwargs={"k":3}),
    llm=model
)

result2 = retriever2.invoke(query)

print("chroma db and MMR retriever")
for i, doc in enumerate(result1):
    print(f"\n--------Result{i+1}----------")
    print(doc.page_content)

print("FAISS db and MultiQueryRetriever retriever")
for i, doc in enumerate(result2):
    print(f"\n--------Result{i+1}----------")
    print(doc.page_content)


