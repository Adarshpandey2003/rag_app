from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredHTMLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient
from typing import List
import os
import traceback
from langchain_core.documents import Document
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200,length_function=len
    )

# Initialize Qdrant client and vectorstore lazily
_client = None
_vectorstore = None

def get_vectorstore():
    """Get or create the vectorstore instance"""
    global _client, _vectorstore
    if _vectorstore is None:
        _client = QdrantClient(path="./qdrant_db")
        _vectorstore = Qdrant(
            client=_client,
            collection_name="documents",
            embeddings=OpenAIEmbeddings()
        )
    return _vectorstore


def load_document_and_split(file_path: str) -> List[Document]:
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".docx"):
        loader = Docx2txtLoader(file_path)
    elif file_path.endswith(".html"):
        loader = UnstructuredHTMLLoader(file_path)
    else:
        raise ValueError("Unsupported file type. Only .pdf, .docx, and .html are supported.")
    documents = loader.load()
    return text_splitter.split_documents(documents)

def index_document_to_qdrant(
        file_path:str, file_id:int) -> bool:
    global _vectorstore, _client
    try:
        print(f"Loading and splitting document: {file_path}")
        splits=load_document_and_split(file_path)
        print(f"Created {len(splits)} splits")

        for split in splits:
            split.metadata["file_id"]=file_id

        print(f"Adding documents to vectorstore...")
        
        # Try to get vectorstore, if collection doesn't exist, create it manually
        try:
            vectorstore = get_vectorstore()
            vectorstore.add_documents(splits)
            print(f"Successfully indexed document with file_id: {file_id}")
        except ValueError as e:
            if "not found" in str(e):
                print(f"Collection doesn't exist, creating it manually...")
                # Create collection manually using the client
                from qdrant_client.models import Distance, VectorParams
                
                # Get embedding dimension
                embeddings = OpenAIEmbeddings()
                sample_embedding = embeddings.embed_query("test")
                vector_size = len(sample_embedding)
                
                # Create the collection
                _client.create_collection(
                    collection_name="documents",
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                print(f"Collection 'documents' created with vector size {vector_size}")
                
                # Now add documents
                vectorstore = get_vectorstore()
                vectorstore.add_documents(splits)
                print(f"Successfully indexed {len(splits)} documents with file_id: {file_id}")
            else:
                print(f"Unexpected ValueError: {e}")
                raise
        
        return True
    except ValueError as ve:
        # Re-raise ValueError to be handled above
        if "not found" in str(ve):
            # This was already handled, but something went wrong
            print(f"Failed to create collection: {ve}")
            return False
        raise
    except Exception as e:
        print(f"Error indexing document: {e}")
        traceback.print_exc()
        return False

def delete_document_from_qdrant(file_id:int):
    try:
        vectorstore = get_vectorstore()
        docs=vectorstore.get(where={"file_id": file_id})
        print(f"Found {len(docs)} documents to delete for file_id {file_id}")

        vectorstore._collection.delete(where={"file_id": file_id})
        print(f"Deleted documents for file_id {file_id}")
        return True
    except Exception as e:
        print(f"Error deleting documents: {e}")
        return False
    