# import basics
import os
import argparse
from dotenv import load_dotenv
from typing import Optional, List

# import langchain
from langchain_community.document_loaders import PyPDFDirectoryLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_openai import OpenAIEmbeddings

# import supabase
from supabase.client import Client, create_client

# load environment variables
load_dotenv()  

def get_supabase_client() -> Client:
    """Initialize and return Supabase client"""
    supabase_url = os.environ.get("SUPABASE_URL")
    supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
    
    if not supabase_url or not supabase_key:
        raise ValueError("SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in environment variables")
    
    return create_client(supabase_url, supabase_key)

def get_embeddings():
    """Initialize and return OpenAI embeddings model"""
    return OpenAIEmbeddings(model="text-embedding-3-small")

def load_documents_from_folder(folder_path: str, file_types: Optional[List[str]] = None):
    """Load documents from a folder with support for multiple file types"""
    if file_types is None:
        file_types = ["pdf", "txt", "md"]
    
    documents = []
    
    # Load PDF files
    if "pdf" in file_types:
        try:
            pdf_loader = PyPDFDirectoryLoader(folder_path)
            pdf_docs = pdf_loader.load()
            documents.extend(pdf_docs)
            print(f"Loaded {len(pdf_docs)} PDF documents")
        except Exception as e:
            print(f"Warning: Could not load PDF documents: {e}")
    
    # Load text files
    if any(t in file_types for t in ["txt", "md"]):
        try:
            text_loader = DirectoryLoader(
                folder_path,
                glob="**/*.txt",
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"}
            )
            text_docs = text_loader.load()
            documents.extend(text_docs)
            print(f"Loaded {len(text_docs)} text documents")
        except Exception as e:
            print(f"Warning: Could not load text documents: {e}")
    
    return documents

def split_documents(documents, chunk_size: int = 1000, chunk_overlap: int = 100):
    """Split documents into chunks"""
    if not documents:
        return []
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    docs = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(docs)} chunks")
    return docs

def ingest_personal_documents(
    folder_path: str,
    user_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100
):
    """Ingest documents as personal documents for a specific user"""
    print(f"Ingesting personal documents for user {user_id} from {folder_path}")
    
    # Initialize clients
    supabase = get_supabase_client()
    embeddings = get_embeddings()
    
    # Load and split documents
    documents = load_documents_from_folder(folder_path)
    if not documents:
        print("No documents found to ingest")
        return
    
    docs = split_documents(documents, chunk_size, chunk_overlap)
    
    # Store in vector store with personal metadata
    vector_store = SupabaseVectorStore.from_documents(
        docs,
        embeddings,
        client=supabase,
        table_name="documents",
        query_name="match_documents",
        chunk_size=chunk_size,
    )
    
    # Update metadata for personal documents
    for doc in docs:
        try:
            # Extract source information
            source = doc.metadata.get("source", "unknown")
            filename = os.path.basename(source) if source != "unknown" else "uploaded_document"
            
            # Create document record in documents table
            doc_data = {
                "title": filename,
                "content": doc.page_content,
                "metadata": doc.metadata,
                "owner_id": user_id,
                "owner_type": "user",
                "created_by": user_id,
                "is_public": False,
                "file_path": source
            }
            
            # Insert into documents table
            response = supabase.table("documents").insert(doc_data).execute()
            if response.data:
                print(f"Successfully ingested personal document: {filename}")
            else:
                print(f"Failed to ingest personal document: {filename}")
                
        except Exception as e:
            print(f"Error ingesting document {source}: {e}")
    
    print(f"Personal document ingestion completed for user {user_id}")

def ingest_shared_documents(
    folder_path: str,
    admin_user_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 100
):
    """Ingest documents as shared documents (admin only)"""
    print(f"Ingesting shared documents as admin {admin_user_id} from {folder_path}")
    
    # Initialize clients
    supabase = get_supabase_client()
    embeddings = get_embeddings()
    
    # Load and split documents
    documents = load_documents_from_folder(folder_path)
    if not documents:
        print("No documents found to ingest")
        return
    
    docs = split_documents(documents, chunk_size, chunk_overlap)
    
    # Store in vector store with shared metadata
    vector_store = SupabaseVectorStore.from_documents(
        docs,
        embeddings,
        client=supabase,
        table_name="documents",
        query_name="match_documents",
        chunk_size=chunk_size,
    )
    
    # Update metadata for shared documents
    for doc in docs:
        try:
            # Extract source information
            source = doc.metadata.get("source", "unknown")
            filename = os.path.basename(source) if source != "unknown" else "shared_document"
            
            # Create document record in documents table
            doc_data = {
                "title": filename,
                "content": doc.page_content,
                "metadata": doc.metadata,
                "owner_id": None,  # Shared documents have no specific owner
                "owner_type": "shared",
                "created_by": admin_user_id,
                "is_public": True,
                "file_path": source
            }
            
            # Insert into documents table
            response = supabase.table("documents").insert(doc_data).execute()
            if response.data:
                print(f"Successfully ingested shared document: {filename}")
            else:
                print(f"Failed to ingest shared document: {filename}")
                
        except Exception as e:
            print(f"Error ingesting document {source}: {e}")
    
    print(f"Shared document ingestion completed by admin {admin_user_id}")

def main():
    """Main function to handle command line arguments and execute ingestion"""
    parser = argparse.ArgumentParser(description="Ingest documents into the vector database")
    parser.add_argument(
        "--folder", 
        "-f", 
        required=True, 
        help="Path to folder containing documents to ingest"
    )
    parser.add_argument(
        "--type", 
        "-t", 
        choices=["personal", "shared"], 
        required=True,
        help="Type of documents to ingest: personal or shared"
    )
    parser.add_argument(
        "--user-id", 
        "-u", 
        required=True,
        help="User ID for personal documents or admin user ID for shared documents"
    )
    parser.add_argument(
        "--chunk-size", 
        "-c", 
        type=int, 
        default=1000,
        help="Chunk size for document splitting (default: 1000)"
    )
    parser.add_argument(
        "--chunk-overlap", 
        "-o", 
        type=int, 
        default=100,
        help="Chunk overlap for document splitting (default: 100)"
    )
    
    args = parser.parse_args()
    
    # Validate folder path
    if not os.path.exists(args.folder):
        print(f"Error: Folder {args.folder} does not exist")
        return
    
    try:
        if args.type == "personal":
            ingest_personal_documents(
                args.folder, 
                args.user_id, 
                args.chunk_size, 
                args.chunk_overlap
            )
        elif args.type == "shared":
            ingest_shared_documents(
                args.folder, 
                args.user_id, 
                args.chunk_size, 
                args.chunk_overlap
            )
        
        print("Document ingestion completed successfully!")
        
    except Exception as e:
        print(f"Error during document ingestion: {e}")

if __name__ == "__main__":
    main()