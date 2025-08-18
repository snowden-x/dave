# Agent Dave - Full Stack Implementation

A modern, full-stack implementation of an Agentic RAG (Retrieval-Augmented Generation) system with a FastAPI backend and React frontend.

## 🏗️ Architecture

- **Backend**: FastAPI with LangChain for AI/ML processing
- **Frontend**: React + TypeScript + shadcn/ui for modern UI
- **Vector Database**: Supabase with OpenAI embeddings
- **LLM**: OpenAI GPT-4o

## 📁 Project Structure

```
agentdave/                    # Backend (FastAPI)
├── main.py                  # FastAPI server
├── core/
│   ├── __init__.py
│   └── agent.py            # LangChain agent logic
├── start_backend.py         # Backend startup script
└── requirements.txt         # Python dependencies

davefront/                   # Frontend (React)
├── src/
│   ├── components/
│   │   ├── ChatInterface.tsx
│   │   ├── Message.tsx
│   │   └── ChatInput.tsx
│   ├── services/
│   │   └── api.ts          # API client
│   ├── types/
│   │   └── chat.ts         # TypeScript interfaces
│   └── App.tsx
├── package.json
└── SETUP.md                # Frontend setup guide
```

## 🚀 Quick Start

### 1. Backend Setup

```bash
cd agentdave

# Install dependencies
pip install -r requirements.txt

# Set environment variables
export SUPABASE_URL="your_supabase_url"
export SUPABASE_SERVICE_KEY="your_supabase_service_key"
export OPENAI_API_KEY="your_openai_api_key"

# Start the backend
python start_backend.py
```

The backend will be available at `http://localhost:8000`

### 2. Frontend Setup

```bash
cd davefront

# Install dependencies
npm install

# Create environment file
echo "VITE_API_URL=http://localhost:8000" > .env.local

# Start the frontend
npm run dev
```

The frontend will be available at `http://localhost:5173`

## 🔧 API Endpoints

- `GET /health` - Health check
- `POST /chat` - Main chat endpoint
- `GET /docs` - Interactive API documentation (Swagger UI)

## ✨ Features

### Backend
- FastAPI with automatic API documentation
- LangChain agent with RAG capabilities
- Supabase vector store integration
- OpenAI GPT-4o integration
- CORS support for frontend communication

### Frontend
- Modern chat interface with shadcn/ui
- Real-time message updates
- Loading states and error handling
- Responsive design
- TypeScript for type safety

### SUPABASE SCRIPT TO CONVERT TO VECTOR STORE
-- Create a table to store your documents
create table
  documents (
    id uuid primary key,
    content text, -- corresponds to Document.pageContent
    metadata jsonb, -- corresponds to Document.metadata
    embedding vector (1536) -- 1536 works for OpenAI embeddings, change if needed
  );

-- Create a function to search for documents
create function match_documents (
  query_embedding vector (1536),
  filter jsonb default '{}'
) returns table (
  id uuid,
  content text,
  metadata jsonb,
  similarity float
) language plpgsql as $$
#variable_conflict use_column
begin
  return query
  select
    id,
    content,
    metadata,
    1 - (documents.embedding <=> query_embedding) as similarity
  from documents
  where metadata @> filter
  order by documents.embedding <=> query_embedding;
end;
$$;
```

### Frontend Development
- Hot module replacement enabled
- TypeScript compilation
- Tailwind CSS for styling

## 📚 Documentation

- **Backend API**: Visit `http://localhost:8000/docs` when running
- **Frontend Setup**: See `davefront/SETUP.md`
- **Original Implementation**: See `agentic_rag_streamlit.py` for the Streamlit version

## 🔒 Environment Variables

Required environment variables:

```bash
SUPABASE_URL=your_supabase_url
SUPABASE_SERVICE_KEY=your_supabase_service_key
OPENAI_API_KEY=your_openai_api_key
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test both backend and frontend
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
