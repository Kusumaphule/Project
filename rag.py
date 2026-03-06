from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader  # Use PyPDFLoader for PDFs
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama

# 1️⃣ Load document
loader = TextLoader("data.txt")  # or PyPDFLoader("document.pdf")
documents = loader.load()

# 2️⃣ Split into chunks
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)

# 3️⃣ Create embeddings
embeddings = OllamaEmbeddings(model="llama3")

# 4️⃣ Store in vector database
db = Chroma.from_documents(chunks, embeddings)

# 5️⃣ Load Ollama model
llm = Ollama(model="llama3")

# 6️⃣ Ask question
query = input("Ask a question: ")

# 7️⃣ Retrieve top 3 relevant chunks
relevant_chunks = db.similarity_search(query, k=3)

# 8️⃣ Combine context
context = "\n".join([doc.page_content for doc in relevant_chunks])

# 9️⃣ Create prompt
prompt = f"Answer the question based on the context below:\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:"

# 10️⃣ Generate answer using .generate()
# Ollama now requires a list of prompts and returns a complex object
response = llm.generate([prompt])

# Extract text from the response object
answer = response.generations[0][0].text

print("\nAnswer:", answer)