from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import List, Optional
import os
import uuid
from dotenv import load_dotenv
from datetime import datetime, timedelta
import jwt
from passlib.context import CryptContext

# Import our agent logic
from core.agent import get_agent_executor

# Import supabase client
from supabase.client import Client, create_client

# Import langchain for vector store integration
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Initialize Supabase client
supabase_url = os.environ.get("SUPABASE_URL")
supabase_key = os.environ.get("SUPABASE_SERVICE_KEY")
supabase: Client = create_client(supabase_url, supabase_key)

app = FastAPI(title="Agentic RAG API", version="1.0.0")

# Security setup
SECRET_KEY = os.environ.get("JWT_SECRET_KEY", "your-secret-key-change-this")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

# Add CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class UserCreate(BaseModel):
    email: str
    password: str
    name: str

class UserLogin(BaseModel):
    email: str
    password: str

class User(BaseModel):
    id: str
    email: str
    name: str
    role: str
    created_at: datetime

class Token(BaseModel):
    access_token: str
    token_type: str

class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str

class ChatRequest(BaseModel):
    message: str
    chat_history: Optional[List[ChatMessage]] = []
    conversation_id: Optional[str] = None  # Add conversation_id for continuing chats

class Source(BaseModel):
    document_id: str
    owner_type: str
    content_excerpt: str
    metadata: dict

class ChatResponse(BaseModel):
    response: str
    sources: Optional[List[Source]] = []
    conversation_id: Optional[str] = None

# New models for chat history
class ConversationCreate(BaseModel):
    title: str

class Conversation(BaseModel):
    id: str
    user_id: str
    title: str
    created_at: datetime
    updated_at: datetime

class MessageCreate(BaseModel):
    conversation_id: str
    content: str
    role: str

class Message(BaseModel):
    id: str
    conversation_id: str
    user_id: str
    content: str
    role: str
    timestamp: datetime

# Database operations
def get_user_by_email(email: str):
    """Get user from Supabase"""
    try:
        response = supabase.table("users").select("*").eq("email", email).execute()
        if response.data:
            return response.data[0]
        return None
    except Exception as e:
        print(f"Error getting user: {e}")
        return None

def create_user(email: str, hashed_password: str, name: str):
    """Create new user in Supabase"""
    try:
        user_data = {
            "email": email,
            "password_hash": hashed_password,
            "name": name,
            "role": "user"
        }
        response = supabase.table("users").insert(user_data).execute()
        return response.data[0] if response.data else None
    except Exception as e:
        print(f"Error creating user: {e}")
        return None

def verify_password(plain_password: str, hashed_password: str):
    """Verify password against hash"""
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str):
    """Hash password"""
    return pwd_context.hash(password)

# Vector store operations for RAG functionality
def get_embeddings():
    """Initialize and return OpenAI embeddings model"""
    return OpenAIEmbeddings(model="text-embedding-3-small")

def sanitize_content(content: str) -> str:
    """Sanitize content by removing null bytes and other problematic characters"""
    if not content:
        return ""
    
    # Remove null bytes and other problematic characters
    sanitized = content.replace('\x00', '')  # Remove null bytes
    sanitized = sanitized.replace('\u0000', '')  # Remove Unicode null bytes
    
    # Remove other problematic Unicode characters
    sanitized = ''.join(char for char in sanitized if ord(char) >= 32 or char in '\n\r\t')
    
    # Normalize line endings
    sanitized = sanitized.replace('\r\n', '\n').replace('\r', '\n')
    
    return sanitized

def get_vector_store():
    """Initialize and return vector store for document search"""
    try:
        embeddings = get_embeddings()
        vector_store = SupabaseVectorStore(
            embedding=embeddings,
            client=supabase,
            table_name="documents_vectors",  # Use separate table for vectors
            query_name="match_documents",
        )
        return vector_store
    except Exception as e:
        print(f"Error initializing vector store: {e}")
        return None

def process_document_for_vector_store(content: str, metadata: dict):
    """Process document content and add to vector store for RAG search - simplified to match working ingest_in_db.py approach"""
    try:
        print(f"🔍 DEBUG: Starting vector store processing with {len(content)} characters")
        
        # Use EXACT same chunking strategy as your buddy's working script
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Same as ingest_in_db.py
            chunk_overlap=100  # Same as ingest_in_db.py
        )
        
        # Create document chunks - simplified approach
        from langchain_core.documents import Document
        doc = Document(page_content=content, metadata=metadata)
        chunks = text_splitter.split_documents([doc])
        
        print(f"🔍 DEBUG: Created {len(chunks)} chunks")
        
        # Generate embeddings and add to vector store - simplified like ingest_in_db.py
        embeddings = get_embeddings()
        vector_store = SupabaseVectorStore.from_documents(
            chunks,
            embeddings,
            client=supabase,
            table_name="documents_vectors",  # Keep our table structure
            query_name="match_documents",
            chunk_size=1000,
        )
        
        print(f"✅ Document added to vector store with embeddings: {metadata.get('document_id', 'Unknown')}")
        return True
        
    except Exception as e:
        print(f"Error processing document for vector store: {e}")
        return False

async def process_document_for_vector_store_async(content: str, metadata: dict):
    """Async version of vector store processing - simplified to match working ingest_in_db.py approach"""
    try:
        print(f"🔍 DEBUG: Starting vector store processing with {len(content)} characters")
        
        # Use EXACT same chunking strategy as your buddy's working script
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,  # Same as ingest_in_db.py
            chunk_overlap=100  # Same as ingest_in_db.py
        )
        
        # Create document chunks - simplified approach
        from langchain_core.documents import Document
        doc = Document(page_content=content, metadata=metadata)
        chunks = text_splitter.split_documents([doc])
        
        print(f"🔍 DEBUG: Created {len(chunks)} chunks")
        
        # Generate embeddings and add to vector store - simplified like ingest_in_db.py
        embeddings = get_embeddings()
        vector_store = SupabaseVectorStore.from_documents(
            chunks,
            embeddings,
            client=supabase,
            table_name="documents_vectors",  # Keep our table structure
            query_name="match_documents",
            chunk_size=1000,
        )
        
        print(f"✅ Document added to vector store with embeddings: {metadata.get('document_id', 'Unknown')}")
        return True
        
    except Exception as e:
        print(f"Error processing document for vector store: {e}")
        return False

def create_access_token(data: dict):
    """Create JWT token"""
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Get current authenticated user"""
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user_id: str = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        
        user = get_user_by_email(user_id)
        if user is None:
            raise HTTPException(status_code=401, detail="User not found")
        
        return user
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

# Authentication endpoints
@app.post("/register", response_model=User)
async def register(user: UserCreate):
    """Register new user"""
    # Check if user already exists
    existing_user = get_user_by_email(user.email)
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    # Create new user
    hashed_password = get_password_hash(user.password)
    new_user = create_user(user.email, hashed_password, user.name)
    
    if not new_user:
        raise HTTPException(status_code=500, detail="Error creating user")
    
    return User(
        id=new_user["id"],
        email=new_user["email"],
        name=new_user["name"],
        role=new_user["role"],
        created_at=new_user["created_at"]
    )

@app.post("/login", response_model=Token)
async def login(user_credentials: UserLogin):
    """Login user"""
    user = get_user_by_email(user_credentials.email)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    if not verify_password(user_credentials.password, user.get("password_hash", "")):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    
    access_token = create_access_token(data={"sub": user["email"]})
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/me", response_model=User)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user information"""
    return current_user

# Existing endpoints (now protected)
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Agentic RAG API is running"}

# Chat history database operations
def create_conversation(user_id: str, title: str):
    """Create new conversation"""
    try:
        conversation_data = {
            "user_id": user_id,
            "title": title
        }
        response = supabase.table("conversations").insert(conversation_data).execute()
        return response.data[0] if response.data else None
    except Exception as e:
        print(f"Error creating conversation: {e}")
        return None

def get_user_conversations(user_id: str):
    """Get all conversations for a user"""
    try:
        response = supabase.table("conversations").select("*").eq("user_id", user_id).order("updated_at", desc=True).execute()
        return response.data if response.data else []
    except Exception as e:
        print(f"Error getting conversations: {e}")
        return []

def get_conversation_messages(conversation_id: str):
    """Get all messages for a conversation"""
    try:
        response = supabase.table("messages").select("*").eq("conversation_id", conversation_id).order("timestamp", desc=False).execute()
        return response.data if response.data else []
    except Exception as e:
        print(f"Error getting messages: {e}")
        return []

def save_message(conversation_id: str, user_id: str, content: str, role: str):
    """Save a message to the database"""
    try:
        message_data = {
            "conversation_id": conversation_id,
            "user_id": user_id,
            "content": content,
            "role": role
        }
        response = supabase.table("messages").insert(message_data).execute()
        return response.data[0] if response.data else None
    except Exception as e:
        print(f"Error saving message: {e}")
        return None

def update_conversation_timestamp(conversation_id: str):
    """Update conversation's updated_at timestamp"""
    try:
        response = supabase.table("conversations").update({
            "updated_at": datetime.utcnow().isoformat()
        }).eq("id", conversation_id).execute()
        return response.data[0] if response.data else None
    except Exception as e:
        print(f"Error updating conversation timestamp: {e}")
        return None

# Chat history endpoints
@app.get("/conversations", response_model=List[Conversation])
async def get_conversations(current_user: User = Depends(get_current_user)):
    """Get all conversations for the current user"""
    conversations = get_user_conversations(current_user["id"])
    return conversations

@app.post("/conversations", response_model=Conversation)
async def create_conversation_endpoint(
    conversation: ConversationCreate,
    current_user: User = Depends(get_current_user)
):
    """Create a new conversation"""
    new_conversation = create_conversation(current_user["id"], conversation.title)
    if not new_conversation:
        raise HTTPException(status_code=500, detail="Error creating conversation")
    
    return Conversation(
        id=new_conversation["id"],
        user_id=new_conversation["user_id"],
        title=new_conversation["title"],
        created_at=new_conversation["created_at"],
        updated_at=new_conversation["updated_at"]
    )

@app.get("/conversations/{conversation_id}/messages", response_model=List[Message])
async def get_messages(
    conversation_id: str,
    current_user: User = Depends(get_current_user)
):
    """Get all messages for a specific conversation"""
    # Verify user owns this conversation
    conversations = get_user_conversations(current_user["id"])
    conversation_ids = [conv["id"] for conv in conversations]
    
    if conversation_id not in conversation_ids:
        raise HTTPException(status_code=404, detail="Conversation not found")
    
    messages = get_conversation_messages(conversation_id)
    return messages

@app.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    current_user: User = Depends(get_current_user)
):
    """Delete a conversation and all its messages"""
    try:
        # Check if user can delete this conversation
        response = supabase.table("conversations").select("*").eq("id", conversation_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        conversation = response.data[0]
        if conversation["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="Cannot delete this conversation")
        
        # Delete all messages first (due to foreign key constraints)
        messages_delete_response = supabase.table("messages").delete().eq("conversation_id", conversation_id).execute()
        print(f"🔍 DEBUG: Deleted {len(messages_delete_response.data) if messages_delete_response.data else 0} messages")
        
        # Delete the conversation
        conversation_delete_response = supabase.table("conversations").delete().eq("id", conversation_id).execute()
        if not conversation_delete_response.data:
            raise HTTPException(status_code=500, detail="Error deleting conversation")
        
        return {"message": "Conversation deleted successfully"}
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting conversation: {str(e)}")

@app.put("/conversations/{conversation_id}")
async def rename_conversation(
    conversation_id: str,
    conversation_update: dict,
    current_user: User = Depends(get_current_user)
):
    """Rename a conversation"""
    try:
        # Check if user can edit this conversation
        response = supabase.table("conversations").select("*").eq("id", conversation_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="Conversation not found")
        
        conversation = response.data[0]
        if conversation["user_id"] != current_user["id"]:
            raise HTTPException(status_code=403, detail="Cannot edit this conversation")
        
        # Only allow title updates
        if "title" not in conversation_update:
            raise HTTPException(status_code=400, detail="Only title can be updated")
        
        # Update the conversation title
        update_response = supabase.table("conversations").update({"title": conversation_update["title"]}).eq("id", conversation_id).execute()
        if not update_response.data:
            raise HTTPException(status_code=500, detail="Error updating conversation")
        
        return update_response.data[0]
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating conversation: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    current_user: User = Depends(get_current_user)
):
    """Main chat endpoint that processes user queries through the agent"""
    try:
        # Get or create conversation
        conversation_id = request.conversation_id
        if not conversation_id:
            # Create new conversation with first message as title
            title = request.message[:50] + "..." if len(request.message) > 50 else request.message
            new_conversation = create_conversation(current_user["id"], title)
            if new_conversation:
                conversation_id = new_conversation["id"]
            else:
                raise HTTPException(status_code=500, detail="Error creating conversation")
        
        # Save user message
        user_message = save_message(conversation_id, current_user["id"], request.message, "user")
        if not user_message:
            raise HTTPException(status_code=500, detail="Error saving user message")
        
        # Get the agent executor
        agent_executor = get_agent_executor()
        
        # Convert chat history to LangChain format if provided
        chat_history = []
        if request.chat_history:
            from langchain_core.messages import HumanMessage, AIMessage
            for msg in request.chat_history:
                if msg.role == "user":
                    chat_history.append(HumanMessage(content=msg.content))
                elif msg.role == "assistant":
                    chat_history.append(AIMessage(content=msg.content))
        
        # Invoke the agent
        result = agent_executor.invoke({
            "input": request.message,
            "chat_history": chat_history
        })
        
        print(f"🔍 DEBUG: Agent result keys: {list(result.keys())}")
        print(f"🔍 DEBUG: Agent result: {result}")
        
        # Extract response and any sources
        response = result["output"]
        sources = []
        
        # Extract sources from the agent's intermediate steps
        print(f"🔍 DEBUG: Checking for intermediate_steps in result...")
        print(f"🔍 DEBUG: Result keys: {list(result.keys())}")
        if "intermediate_steps" in result:
            print(f"🔍 DEBUG: Found intermediate_steps: {len(result['intermediate_steps'])} steps")
            for i, step in enumerate(result["intermediate_steps"]):
                print(f"🔍 DEBUG: Step {i}: {step}")
                print(f"🔍 DEBUG: Step type: {type(step)}, length: {len(step) if hasattr(step, '__len__') else 'N/A'}")
                if len(step) > 1:
                    # The retrieve tool returns (content, retrieved_docs)
                    if isinstance(step[1], list) and len(step[1]) > 0:
                        # These are the retrieved documents
                        for doc in step[1]:
                            if hasattr(doc, 'metadata') and hasattr(doc, 'page_content'):
                                # Create a clean source object
                                source = {
                                    "document_id": doc.metadata.get("document_id", "Unknown"),
                                    "owner_type": doc.metadata.get("owner_type", "Unknown"),
                                    "content_excerpt": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                                    "metadata": doc.metadata
                                }
                                sources.append(source)
                    elif hasattr(step[1], 'metadata') and hasattr(step[1], 'page_content'):
                        # Single document case
                        doc = step[1]
                        source = {
                            "document_id": doc.metadata.get("document_id", "Unknown"),
                            "owner_type": doc.metadata.get("owner_type", "Unknown"),
                            "content_excerpt": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                            "metadata": doc.metadata
                        }
                        sources.append(source)
        
        # Save assistant message
        assistant_message = save_message(conversation_id, current_user["id"], response, "assistant")
        if not assistant_message:
            print("Warning: Could not save assistant message")
        
        # Update conversation timestamp
        update_conversation_timestamp(conversation_id)
        
        return ChatResponse(
            response=response, 
            sources=sources,
            conversation_id=conversation_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat request: {str(e)}")

# User management endpoints (admin only)
@app.get("/users", response_model=List[User])
async def get_all_users(current_user: User = Depends(get_current_user)):
    """Get all users (admin only)"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    try:
        response = supabase.table("users").select("*").execute()
        return response.data if response.data else []
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching users: {str(e)}")

@app.post("/users", response_model=User)
async def create_user_admin(
    user_data: UserCreate,
    current_user: User = Depends(get_current_user)
):
    """Create new user (admin only)"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    # Check if user already exists
    existing_user = get_user_by_email(user_data.email)
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    # Create new user
    hashed_password = get_password_hash(user_data.password)
    new_user = create_user(user_data.email, hashed_password, user_data.name)
    
    if not new_user:
        raise HTTPException(status_code=500, detail="Error creating user")
    
    return User(
        id=new_user["id"],
        email=new_user["email"],
        name=new_user["name"],
        role=new_user["role"],
        created_at=new_user["created_at"]
    )

@app.put("/users/{user_id}", response_model=User)
async def update_user(
    user_id: str,
    user_update: dict,
    current_user: User = Depends(get_current_user)
):
    """Update user (admin only)"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    try:
        # Don't allow updating own role to non-admin
        if user_id == current_user["id"] and user_update.get("role") != "admin":
            raise HTTPException(status_code=400, detail="Cannot change your own role")
        
        # Hash password if provided
        if "password_hash" in user_update and user_update["password_hash"]:
            user_update["password_hash"] = get_password_hash(user_update["password_hash"])
        
        response = supabase.table("users").update(user_update).eq("id", user_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="User not found")
        
        updated_user = response.data[0]
        return User(
            id=updated_user["id"],
            email=updated_user["email"],
            name=updated_user["name"],
            role=updated_user["role"],
            created_at=updated_user["created_at"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating user: {str(e)}")

@app.delete("/users/{user_id}")
async def delete_user(
    user_id: str,
    current_user: User = Depends(get_current_user)
):
    """Delete user (admin only)"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    # Don't allow deleting yourself
    if user_id == current_user["id"]:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")
    
    try:
        response = supabase.table("users").delete().eq("id", user_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="User not found")
        
        return {"message": "User deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting user: {str(e)}")

# Document management endpoints
@app.get("/documents", response_model=List[dict])
async def get_documents(current_user: User = Depends(get_current_user)):
    """Get documents accessible to the current user"""
    try:
        # Get user's personal documents
        personal_response = supabase.table("documents").select("*").eq("owner_id", current_user["id"]).execute()
        personal_docs = personal_response.data if personal_response.data else []
        
        # Get shared documents
        shared_response = supabase.table("documents").select("*").eq("owner_type", "shared").execute()
        shared_docs = shared_response.data if shared_response.data else []
        
        # Combine and format documents
        all_docs = []
        for doc in personal_docs:
            all_docs.append({
                **doc,
                "can_edit": True,
                "can_delete": True
            })
        
        for doc in shared_docs:
            can_edit = current_user["role"] == "admin"
            can_delete = current_user["role"] == "admin"
            all_docs.append({
                **doc,
                "can_edit": can_edit,
                "can_delete": can_delete
            })
        
        return all_docs
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching documents: {str(e)}")

@app.post("/documents", response_model=dict)
async def create_document(
    document_data: dict,
    current_user: User = Depends(get_current_user)
):
    """Create new document"""
    try:
        print(f"🔍 DEBUG: Starting personal document creation...")
        
        # Sanitize content before database storage
        sanitized_content = sanitize_content(document_data.get("content", ""))
        print(f"🔍 DEBUG: Content sanitized, length: {len(sanitized_content)} characters")
        
        # Set document ownership
        doc_data = {
            **document_data,
            "content": sanitized_content,  # Use sanitized content
            "owner_id": current_user["id"],
            "owner_type": "user",
            "created_by": current_user["id"],
            "is_public": False
        }
        
        print(f"🔍 DEBUG: About to insert document with {len(doc_data.get('content', ''))} characters")
        print(f"🔍 DEBUG: Document data keys: {list(doc_data.keys())}")
        
        # Store in documents table
        print(f"🔍 DEBUG: Executing database insert...")
        try:
            # Try with extended timeout for large documents
            response = supabase.table("documents").insert(doc_data).execute()
            print(f"🔍 DEBUG: Database insert completed successfully")
        except Exception as insert_error:
            print(f"🔍 DEBUG: First insert attempt failed: {insert_error}")
            # If that fails, try with a smaller content chunk
            if len(sanitized_content) > 1000000:  # If > 1MB
                print(f"🔍 DEBUG: Document is very large ({len(sanitized_content)} chars), trying with truncated content...")
                truncated_content = sanitized_content[:1000000] + "\n\n[Content truncated due to size. Full content available in vector store.]"
                # Keep original for vector store, but use truncated for database
                doc_data["content"] = truncated_content
                response = supabase.table("documents").insert(doc_data).execute()
                print(f"🔍 DEBUG: Database insert with truncated content completed successfully")
            else:
                raise insert_error
        
        if not response.data:
            raise HTTPException(status_code=500, detail="Error creating document")
        
        created_doc = response.data[0]
        
        # Process for vector store (RAG functionality) - Async to avoid timeouts
        try:
            # Prepare metadata for vector store
            vector_metadata = {
                "owner_id": current_user["id"],
                "owner_type": "user",
                "created_by": current_user["id"],
                "is_public": False,
                "document_id": created_doc["id"]
            }
            
            # Re-enabled: Vector store processing now that timeout is fixed
            import asyncio
            asyncio.create_task(
                process_document_for_vector_store_async(sanitized_content, vector_metadata)
            )
            print(f"✅ Vector store processing started in background")
        except Exception as e:
            print(f"Warning: Document created but vector store processing failed: {e}")
        
        return created_doc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating document: {str(e)}")

@app.post("/documents/shared", response_model=dict)
async def create_shared_document(
    document_data: dict,
    current_user: User = Depends(get_current_user)
):
    """Create shared document (admin only)"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    
    try:
        print(f"🔍 DEBUG: Starting shared document creation...")
        
        # Sanitize content before database storage
        sanitized_content = sanitize_content(document_data.get("content", ""))
        print(f"🔍 DEBUG: Content sanitized, length: {len(sanitized_content)} characters")
        
        # Set document as shared
        doc_data = {
            **document_data,
            "content": sanitized_content,  # Use sanitized content
            "owner_type": "shared",
            "owner_id": None,
            "created_by": current_user["id"],
            "is_public": True
        }
        
        print(f"🔍 DEBUG: About to insert document with {len(doc_data.get('content', ''))} characters")
        print(f"🔍 DEBUG: Document data keys: {list(doc_data.keys())}")
        
        # Store in documents table
        print(f"🔍 DEBUG: Executing database insert...")
        try:
            # Try with extended timeout for large documents
            response = supabase.table("documents").insert(doc_data).execute()
            print(f"🔍 DEBUG: Database insert completed successfully")
        except Exception as insert_error:
            print(f"🔍 DEBUG: First insert attempt failed: {insert_error}")
            # If that fails, try with a smaller content chunk
            if len(sanitized_content) > 1000000:  # If > 1MB
                print(f"🔍 DEBUG: Document is very large ({len(sanitized_content)} chars), trying with truncated content...")
                truncated_content = sanitized_content[:1000000] + "\n\n[Content truncated due to size. Full content available in vector store.]"
                doc_data["content"] = truncated_content
                response = supabase.table("documents").insert(doc_data).execute()
                print(f"🔍 DEBUG: Database insert with truncated content completed successfully")
            else:
                raise insert_error
        
        if not response.data:
            raise HTTPException(status_code=500, detail="Error creating shared document")
        
        created_doc = response.data[0]
        
        # Process for vector store (RAG functionality) - Async to avoid timeouts
        try:
            # Prepare metadata for vector store
            vector_metadata = {
                "owner_type": "shared",
                "created_by": current_user["id"],
                "is_public": True,
                "document_id": created_doc["id"]
            }
            
            # Re-enabled: Vector store processing now that timeout is fixed
            import asyncio
            asyncio.create_task(
                process_document_for_vector_store_async(sanitized_content, vector_metadata)
            )
            print(f"✅ Vector store processing started in background")
        except Exception as e:
            print(f"Warning: Shared document created but vector store processing failed: {e}")
        
        return created_doc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error creating shared document: {str(e)}")

@app.put("/documents/{document_id}", response_model=dict)
async def update_document(
    document_id: str,
    document_update: dict,
    current_user: User = Depends(get_current_user)
):
    """Update document"""
    try:
        # Check if user can edit this document
        response = supabase.table("documents").select("*").eq("id", document_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="Document not found")
        
        document = response.data[0]
        
        # Check permissions
        can_edit = (
            document["owner_id"] == current_user["id"] or  # Personal document
            (document["owner_type"] == "shared" and current_user["role"] == "admin")  # Shared document + admin
        )
        
        if not can_edit:
            raise HTTPException(status_code=403, detail="Cannot edit this document")
        
        # Sanitize content if it's being updated
        if "content" in document_update:
            document_update["content"] = sanitize_content(document_update["content"])
        
        # Update document
        update_response = supabase.table("documents").update(document_update).eq("id", document_id).execute()
        if not update_response.data:
            raise HTTPException(status_code=500, detail="Error updating document")
        
        updated_doc = update_response.data[0]
        
        # Update vector store if content changed
        if "content" in document_update:
            try:
                # Prepare metadata for vector store update
                vector_metadata = {
                    "owner_id": updated_doc.get("owner_id"),
                    "owner_type": updated_doc.get("owner_type"),
                    "created_by": updated_doc.get("created_by"),
                    "is_public": updated_doc.get("is_public", False),
                    "document_id": document_id
                }
                
                # Remove old entries and add updated content
                # Note: This is a simplified approach - in production you might want more sophisticated vector store management
                process_document_for_vector_store(document_update["content"], vector_metadata)
            except Exception as e:
                print(f"Warning: Document updated but vector store processing failed: {e}")
        
        return updated_doc
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error updating document: {str(e)}")

@app.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    current_user: User = Depends(get_current_user)
):
    """Delete document"""
    try:
        # Check if user can delete this document
        response = supabase.table("documents").select("*").eq("id", document_id).execute()
        if not response.data:
            raise HTTPException(status_code=404, detail="Document not found")
        
        document = response.data[0]
        
        # Check permissions
        can_delete = (
            document["owner_id"] == current_user["id"] or  # Personal document
            (document["owner_type"] == "shared" and current_user["role"] == "admin")  # Shared document + admin
        )
        
        if not can_delete:
            raise HTTPException(status_code=403, detail="Cannot delete this document")
        
        # Delete document
        delete_response = supabase.table("documents").delete().eq("id", document_id).execute()
        if not delete_response.data:
            raise HTTPException(status_code=500, detail="Error deleting document")
        
        # Clean up vector store - remove all chunks associated with this document
        try:
            print(f"🔍 DEBUG: Cleaning up vector store for document {document_id}")
            # Delete all vector chunks for this document
            vector_delete_response = supabase.table("documents_vectors").delete().eq("metadata->>document_id", document_id).execute()
            print(f"🔍 DEBUG: Deleted {len(vector_delete_response.data) if vector_delete_response.data else 0} vector chunks")
        except Exception as e:
            print(f"⚠️  Warning: Vector store cleanup failed: {e}")
            # Don't fail the delete operation if vector cleanup fails
        
        return {"message": "Document deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
