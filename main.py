from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from typing import List, Optional
import os
from dotenv import load_dotenv
from datetime import datetime, timedelta
import jwt
from passlib.context import CryptContext

# Import our agent logic
from core.agent import get_agent_executor

# Import supabase client
from supabase.client import Client, create_client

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
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # Vite dev server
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

class ChatResponse(BaseModel):
    response: str
    sources: Optional[List[dict]] = []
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
        response = supabase.table("messages").select("*").eq("conversation_id", conversation_id).order("timestamp", asc=True).execute()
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
        
        # Extract response and any sources
        response = result["output"]
        sources = []
        
        # Try to extract sources from the result if available
        if "intermediate_steps" in result:
            for step in result["intermediate_steps"]:
                if len(step) > 1 and hasattr(step[1], 'metadata'):
                    sources.append(step[1].metadata)
        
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
