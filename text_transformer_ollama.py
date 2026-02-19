from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1: Initialize Ollama Model
llm = ChatOllama(
    model="llama3.2:1b",
    temperature=0.3
)


# Step 2: Prompt Template
prompt = PromptTemplate(
    input_variables=["text"],
    template="""
You are an AI text assistant.

Given the paragraph below, perform the following tasks:

1. Provide a short summary (3-4 lines)
2. Identify the tone (Formal / Casual / Technical)
3. Rewrite the paragraph in a clear and improved way

Paragraph:
{text}

Return output in plain text format:

Summary:
...

Tone:
...

Improved Version:
...
"""
)

# Step 3: Output Parser
parser = StrOutputParser()

# Step 4: Chain
chain = prompt | llm | parser

# Step 5: Run
if __name__ == "__main__":
    user_input = input("Enter a paragraph:\n")

    result = chain.invoke({"text": user_input})

    print("\n--- Output ---\n")
    print(result)
