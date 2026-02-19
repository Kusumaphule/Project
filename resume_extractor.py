from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

# Model
llm = ChatOllama(
    model="llama3.2:1b",
    temperature=0
)

# Parser
parser = JsonOutputParser()

# Improved Prompt (VERY IMPORTANT)
prompt = PromptTemplate(
    input_variables=["resume_text"],
    template="""
You are an information extraction system.

Extract the following details from the resume text.

Rules:
- Extract full name
- Extract email
- Extract all skills as a list
- Extract total years of experience as a number
- Extract education qualifications as a list
- If information is missing, make a reasonable guess
- Return ONLY valid JSON
- Do not return explanation or text

Required JSON format:
{{
  "name": "",
  "email": "",
  "skills": [],
  "experience_years": 0,
  "education": []
}}

Resume Text:
{resume_text}
"""
)

# Chain
chain = prompt | llm | parser

# Run
if __name__ == "__main__":
    resume_input = input("Paste resume text:\n")

    try:
        result = chain.invoke({"resume_text": resume_input})
        print("\n--- Extracted Information ---\n")
        print(result)

    except OutputParserException:
        print("Error: Invalid JSON output.")
