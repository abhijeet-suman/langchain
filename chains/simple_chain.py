from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=1.5, max_tokens=3000)

class report(BaseModel):
    topic: str = Field(description="The topic of the questions")
    full_report: str = Field(description="full_report about the topic")

parser1 = PydanticOutputParser(pydantic_object=report)

class points(BaseModel):
    topic: str = Field(description="The topic of the questions")
    facts: list[str] = Field(description="List of 5 facts from the report")

parser2 = PydanticOutputParser(pydantic_object=points)

prompt1 = PromptTemplate(
    template="generate an interesting report about {topic}.\n\n{format_instructions}",
    input_variables=["topic"],
    partial_variables={"format_instructions": parser1.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template="generate 5 interesting points for the following report about {topic}:\n{full_report}\n\n{format_instructions}",
    input_variables=["topic", "full_report"],
    partial_variables={"format_instructions": parser2.get_format_instructions()}
)

chain = prompt1 | model | parser1 | (lambda res: res.model_dump()) | prompt2 | model | parser2 | (lambda res : {f"{i+1}": f for i,f in enumerate(res.facts)})

result = chain.invoke({"topic": "space exploration"})

print(result)

chain.get_graph().print_ascii()