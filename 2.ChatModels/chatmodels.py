from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=1.5, max_tokens=100)

result = model.invoke("what is love in one line?")

print(result)
