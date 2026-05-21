# Dockerized RAG Document Intelligence App

A containerized Retrieval-Augmented Generation (RAG) application that enables users to query documents using natural language and receive context-aware AI responses.

## Features
- Upload and process documents for knowledge extraction  
- Chunking and preprocessing of text data  
- Semantic search using vector embeddings  
- Context-aware answers using RAG pipeline  
- REST API built with FastAPI  
- Fully containerized using Docker and Docker Compose  

## Tech Stack
- FastAPI  
- Python  
- Docker & Docker Compose  
- Vector Embeddings (Sentence Transformers / OpenAI)  
- FAISS / ChromaDB (Vector Database)  
- PostgreSQL (for metadata storage)

## System Design
The application follows a Retrieval-Augmented Generation (RAG) pipeline:

- Documents are ingested and preprocessed  
- Text is split into chunks for better context handling  
- Embeddings are generated for each chunk  
- Vectors are stored in a vector database  
- User queries are converted into embeddings  
- Most relevant chunks are retrieved using similarity search  
- An LLM generates responses using retrieved context

## Use Cases
- AI-powered document search systems
- Internal company knowledge base assistants
- Legal / policy document Q&A systems
- Research paper and academic document querying
