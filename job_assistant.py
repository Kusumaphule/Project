from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field
from typing import List

# ==========================
# Initialize Ollama Model
# ==========================
llm = ChatOllama(
    model="llama3.2:latest",   # Recommended for stability
    temperature=0
)

# =====================================================
# Feature 1: Job Description Analyzer (Pydantic)
# =====================================================

class JobDetails(BaseModel):
    job_title: str = Field(description="Job title")
    required_skills: List[str] = Field(description="Technical skills required")
    experience_required: int = Field(description="Years of experience required")
    tools: List[str] = Field(description="Tools or technologies")
    soft_skills: List[str] = Field(description="Soft skills required")

job_parser = PydanticOutputParser(pydantic_object=JobDetails)

job_prompt = PromptTemplate(
    input_variables=["job_description"],
    template="""
You are an information extraction system.

Extract structured job information.

Rules:
- Return ONLY valid JSON
- Do NOT add explanation
- experience_required must be a number
- required_skills, tools, soft_skills must be lists

{format_instructions}

Job Description:
{job_description}
""",
    partial_variables={"format_instructions": job_parser.get_format_instructions()}
)

job_chain = job_prompt | llm | job_parser

# =====================================================
# Feature 2: Resume Improvement Suggestions
# =====================================================

class ResumeSuggestions(BaseModel):
    missing_skills: List[str]
    improvement_points: List[str]
    overall_fit_summary: str

resume_parser = PydanticOutputParser(pydantic_object=ResumeSuggestions)

resume_prompt = PromptTemplate(
    input_variables=["job_details", "resume_text"],
    template="""
You are an AI career assistant.

Compare the job requirements with the candidate resume.

Rules:
- Return ONLY valid JSON
- Do NOT add extra text
- missing_skills and improvement_points must be lists

Job Details:
{job_details}

Candidate Resume:
{resume_text}

{format_instructions}
""",
    partial_variables={"format_instructions": resume_parser.get_format_instructions()}
)

resume_chain = resume_prompt | llm | resume_parser

# =====================================================
# Feature 3: Cover Letter Generator (StrOutputParser)
# =====================================================

cover_parser = StrOutputParser()

cover_prompt = PromptTemplate(
    input_variables=["job_title", "resume_text"],
    template="""
Write a professional cover letter.

Job Title: {job_title}

Candidate Resume:
{resume_text}

The letter should be:
- Formal
- Professional
- 150-200 words
- No extra explanation
"""
)

cover_chain = cover_prompt | llm | cover_parser

# =====================================================
# Main Program
# =====================================================

if __name__ == "__main__":
    print("Enter Job Description (one line):")
    job_description = input()

    print("\nEnter Candidate Resume (one line):")
    resume_text = input()

    try:
        # Feature 1: Extract Job Details
        job_details = job_chain.invoke({"job_description": job_description})
        print("\n--- Job Details ---")
        print(job_details)

        # Feature 2: Resume Suggestions
        suggestions = resume_chain.invoke({
            "job_details": job_details.model_dump(),
            "resume_text": resume_text
        })
        print("\n--- Resume Suggestions ---")
        print(suggestions)

        # Feature 3: Cover Letter
        cover_letter = cover_chain.invoke({
            "job_title": job_details.job_title,
            "resume_text": resume_text
        })
        print("\n--- Cover Letter ---\n")
        print(cover_letter)

    except OutputParserException:
        print("\nError: Model output format issue. Please try again with clearer input.")
