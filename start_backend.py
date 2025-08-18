#!/usr/bin/env python3
"""
Startup script for the Agentic RAG FastAPI backend
"""

if __name__ == "__main__":
    print("🚀 Starting Agentic RAG Backend...")
    print("📍 Backend will be available at: http://localhost:8000")
    print("📚 API Documentation at: http://localhost:8000/docs")
    print("🔍 Health check at: http://localhost:8000/health")
    print("\nPress Ctrl+C to stop the server")
    
    import uvicorn
    
    uvicorn.run(
        "main:app",  # Use import string for reload mode
        host="0.0.0.0", 
        port=8000,
        reload=True,  # Enable auto-reload during development
        log_level="info"
    )
