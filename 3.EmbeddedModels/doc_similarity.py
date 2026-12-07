import os
os.environ["HF_HOME"] = r"D:\playground\LangChain\huggingface_cache"

from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "The capital of France is Paris.",
    "The capital of India is New Delhi.",
    "The capital of Japan is Tokyo.",
    "The capital of Germany is Berlin.",
    "The capital of Australia is Canberra.",
    "The capital of Canada is Ottawa."]

query = "What is the capital of India?"

doc_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

similarities = cosine_similarity([query_embedding], doc_embeddings)
print(len(query_embedding))

most_similar = sorted(enumerate(similarities[0]), key=lambda x: x[1], reverse=True)
print("Most similar document:", documents[most_similar[0][0]])