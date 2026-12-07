from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.load import loads

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=.2, max_tokens=1000)

with open("template.json", "r", encoding="utf-8") as f:
    loaded_json = f.read()

loaded_prompt = loads(loaded_json, allowed_objects=[PromptTemplate])

input_descriptive_words = int(input("Enter max descriptive words: "))
input_procedural_words = int(input("Enter max procedural words: "))
input_paragraph_sentences = int(input("Enter max paragraph sentences: "))
system_prompt = loaded_prompt.format( max_procedural_words=input_procedural_words, max_descriptive_words=input_descriptive_words, max_paragraph_sentences=input_paragraph_sentences)

history =[
    {"role": "system", "content": system_prompt}
]
while True:
    user_input = input("User: ").strip()
    if user_input.lower() == "exit":
            break
    
    history.append({"role": "user", "content": user_input})
    result = model.invoke(history)
    history.append({"role": "assistant", "content": result.content})
    print("AI:", result.content)
    print("tokens used:", result.usage_metadata)



