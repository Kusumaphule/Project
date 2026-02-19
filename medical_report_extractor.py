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
    model="llama3.2:latest",   # Use latest for better accuracy
    temperature=0
)

# =====================================================
# Feature 1: Patient Information Extraction
# =====================================================
class PatientInfo(BaseModel):
    patient_name: str = Field(description="Full name of patient")
    age: int = Field(description="Age in years")
    gender: str = Field(description="Gender: Male/Female/Other")
    diagnosis: str = Field(description="Primary diagnosis")
    prescribed_medications: List[str] = Field(description="List of prescribed medications")

patient_parser = PydanticOutputParser(pydantic_object=PatientInfo)

patient_prompt = PromptTemplate(
    input_variables=["medical_report"],
    template="""
You are a medical information extraction system.

Extract patient information from the medical report.

Rules:
- Return ONLY valid JSON
- Do NOT add explanation
- prescribed_medications must be a list
- age must be a number

{format_instructions}

Medical Report:
{medical_report}
""",
    partial_variables={"format_instructions": patient_parser.get_format_instructions()}
)

patient_chain = patient_prompt | llm | patient_parser

# =====================================================
# Feature 2: Risk Assessment Summary
# =====================================================
class RiskAssessment(BaseModel):
    severity_level: str = Field(description="Severity level: Low, Medium, High, Critical")
    critical_findings: List[str] = Field(description="List of critical findings")
    recommended_actions: List[str] = Field(description="Recommended medical actions")

risk_parser = PydanticOutputParser(pydantic_object=RiskAssessment)

risk_prompt = PromptTemplate(
    input_variables=["medical_report"],
    template="""
You are a medical risk assessment assistant.

Analyze the medical report and extract ONLY structured risk information.

Rules:
- Return ONLY valid JSON
- critical_findings and recommended_actions must be lists
- severity_level must be one of: Low, Medium, High, Critical
- Do NOT add any extra text or explanation
- Ensure JSON is valid and parsable

{format_instructions}

Medical Report:
{medical_report}
""",
    partial_variables={"format_instructions": risk_parser.get_format_instructions()}
)


risk_chain = risk_prompt | llm | risk_parser

# =====================================================
# Feature 3: Doctor-Friendly Summary (Plain Text)
# =====================================================
summary_parser = StrOutputParser()

summary_prompt = PromptTemplate(
    input_variables=["medical_report"],
    template="""
You are a medical assistant.

Generate a concise, doctor-friendly summary of the following medical report.

Requirements:
- Plain text only
- Short and precise
- Do NOT include explanations or JSON

Medical Report:
{medical_report}
"""
)

summary_chain = summary_prompt | llm | summary_parser

# =====================================================
# Main Program
# =====================================================
if __name__ == "__main__":
    print("Enter Medical Report (single line or multi-line text):")
    medical_report = input()

    try:
        # Feature 1: Patient Info
        patient_info = patient_chain.invoke({"medical_report": medical_report})
        print("\n--- Patient Information ---")
        print(patient_info)

        # Feature 2: Risk Assessment
        risk_info = risk_chain.invoke({"medical_report": medical_report})
        print("\n--- Risk Assessment ---")
        print(risk_info)

        # Feature 3: Doctor-Friendly Summary
        doctor_summary = summary_chain.invoke({"medical_report": medical_report})
        print("\n--- Doctor-Friendly Summary ---\n")
        print(doctor_summary)

    except OutputParserException:
        print("\nError: Model output was not in correct format. Try again with clearer report.")
