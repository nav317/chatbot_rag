import chromadb

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
from ollama import Client
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# 1. Initialize the embeddings model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

load_dotenv()

client = Client(
    host='https://ollama.com',
    headers={'Authorization': 'Bearer ' + os.getenv('OLLAMA_API_KEY')}
)

# 1. Load the PDF file

loader = PyPDFLoader("margin-tnc-trading.pdf")  # Replace with your file path
pdf_document = loader.load()

# 2. Load text file
# Load a single .txt file
loader = TextLoader("margin_trading.txt", encoding="utf-8")
text_document = loader.load()

total_documents = pdf_document + text_document

#total_documents.append(text_document)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Maximum number of characters per chunk
    chunk_overlap=200,  # Overlap between consecutive chunks to preserve context
    separators=["\n\n", "\n", " ", ""],
)

# 3. Split the loaded PDF documents into chunks
chunks = text_splitter.split_documents(total_documents)

chroma_client = chromadb.Client()

# 1. Create and automatically save to disk
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"  # Directory path where SQLite files are saved
)

'''
# 2. Reload existing store from disk
vector_store = Chroma(
    collection_name="langchain",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)
'''

# switch \`create_collection\` to \`get_or_create_collection\` to avoid creating a new collection every time
collection = chroma_client.get_or_create_collection(name="my_collection")

# switch \`add\` to \`upsert\` to avoid adding the same documents every time
collection.upsert(
    documents=[chunk.page_content for chunk in chunks],
    ids=[f"id{i}" for i, chunk in enumerate(chunks, start=1)]
)


system_prompt = 'answer only from the provided context'



messages = [
    {
     "role": "system",
     'content': system_prompt,
    }
]

def chat(user_input):

    results = collection.query(
        query_texts=[user_input],  # Chroma will embed this for you
        n_results=3,  # how many results to return
        # where=metadata_filter
    )

    data = str(results['documents'][0])

    user_prompt = f"Context:\n{data}\n\nQuestion: {user_input}"

    # 2. Add user message to history
    messages.append({"role": "user", "content": user_prompt})

    # 3. Pass the FULL history to the model
    response = client.chat('gpt-oss:120b', messages=messages, stream=False)
    reply = response.message.content

    #reply = response.choices[0].message["content"]

    # 4. Save the assistant's response to history for next turn
    messages.append({"role": "assistant", "content": reply})

    return reply


# Interactive Terminal Loop
print("Chatbot initialized! Type 'quit' to exit.\n")
while True:
  user_text = input("You: ")
  if user_text.lower() == "quit":
    break

  bot_response = chat(user_text)
  print("Bot: " + bot_response + "\n")

