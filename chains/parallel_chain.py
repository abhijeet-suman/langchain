from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=1.5, max_tokens=3000)

prompt1 = PromptTemplate(
    template="generate an short and simple note from the following text.\n {text}",
    input_variables=["text"]
)

prompt2 = PromptTemplate(
    template="generate 5 short questions and answers for the following text:\n{text}",
    input_variables=["text"]
)

prompt3 = PromptTemplate(
    template="find important subtopics titles for the following text:\n{text}",
    input_variables=["text"]
)

prompt4 = PromptTemplate(
    template="merge the following into a single document:\n subtopics -> {subtopics}\n notes -> {notes}\n questions and answers -> {questions_and_answers}",
    input_variables=["notes", "questions_and_answers", "subtopics"]
)

parser = StrOutputParser()

parallel_chain = RunnableParallel({
    "notes": prompt1 | model | parser,
    "questions_and_answers": prompt2 | model | parser,
    "subtopics": prompt3 | model | parser
})

merge_chain = parallel_chain | prompt4 | model | parser

result = merge_chain.invoke({"text": """Space exploration is the ongoing discovery and exploration of celestial structures in outer space by means of continuously evolving and growing space technology. 
                                        While the study of space is carried out mainly by astronomers with telescopes, its physical exploration though is conducted both by unmanned robotic space probes and human spaceflight.
                                        Space exploration has often been used as a proxy competition for geopolitical rivalries such as the Cold War. 
                                        The early era of space exploration was driven by a 'Space Race' between the Soviet Union and the United States. 
                                        With the substantial completion of the International Space Station (ISS) in 2011, crews from multiple nations have begun to work together on a single orbiting research facility. 
                                        The ISS provides a platform to conduct scientific research in an environment that cannot be replicated on Earth. 
                                        The knowledge gained from space exploration has led to many technological advancements and has inspired generations of scientists and engineers."""})


print(result)

merge_chain.get_graph().print_ascii()