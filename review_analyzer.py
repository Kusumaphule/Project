from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field
from typing import List

# Step 1: Define Pydantic Model
class ReviewAnalysis(BaseModel):
    sentiment: str = Field(description="Overall sentiment: Positive, Negative, or Neutral")
    rating: int = Field(description="Rating from 1 to 5")
    key_features: List[str] = Field(description="Important product features mentioned")
    improvement_suggestions: List[str] = Field(description="Suggested improvements")

# Step 2: Create Parser
parser = PydanticOutputParser(pydantic_object=ReviewAnalysis)

# Step 3: Initialize Ollama Model
llm = ChatOllama(
    model="llama3.2:latest",
    temperature=0
)

# Step 4: Prompt with format instructions
prompt = PromptTemplate(
    input_variables=["review"],
    template="""
You are a product review analysis system.

Analyze the review and extract:
- sentiment (Positive / Negative / Neutral)
- rating (1 to 5)
- key product features mentioned
- improvement suggestions

{format_instructions}

Review:
{review}
""",
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

# Step 5: Create Chain
chain = prompt | llm | parser

# Step 6: Run with Error Handling
if __name__ == "__main__":
    review_text = input("Enter product review:\n")

    try:
        result = chain.invoke({"review": review_text})
        print("\n--- Analysis Result ---\n")
        print(result)

    except OutputParserException:
        print("\nError: Model output was not in correct format. Try again with a clearer review.")
