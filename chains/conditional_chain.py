from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=1.5, max_tokens=3000)

parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment : Literal["positive", "negative","neutral"] = Field(description="the sentiment of the review")

senti_parser = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="classify the following text into positive, negative, or neutral:\n{text}\n\n{format_instructions}",
    input_variables=["text"],
    partial_variables={"format_instructions": senti_parser.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template ="write a appropriate response for the positive feedback in 1 line.\n{feedback}",
    input_variables=["feedback"]
)

prompt3 = PromptTemplate(
    template ="write a appropriate response for the negative feedback in 1 line.\n{feedback}",
    input_variables=["feedback"]
)

classifier_chain = prompt1 | model | senti_parser

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt2 | model | parser),
    (lambda x: x.sentiment == "negative", prompt3 | model | parser),
    (lambda x: "Thank you for your feedback!")
)

chain = classifier_chain | branch_chain

result = chain.invoke({"text": "this is a 12 out of 10 phone! but it is not for me but i loved in the ugliest way possible."})

print(result)

chain.get_graph().print_ascii()