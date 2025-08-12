# PDF Question Answering with Sentence Transformers + Text2Text Generation (FLAN-T5-Small)

This project implements a simple document retrieval API using Sentence Transformers for semantic research and Text2Text Generation with FLAN T5 Small for generating text. It loads a PDF, split it into chunks, encodes them into embeddings, and allows you to answer a question.

Project Structure:
```
.
├── documents/                                 # Folder for PDFs
│   └── Clark - ELECTRA PRE-TRAINING TEXT ENCODERS.pdf
├── model_with_generation.py
├── model_without_generation.py                                    
├── requirements.txt                           
└── README.md
```
## Tools
- Python
- sentence_transformers
- PyPDF2
- FastAPI

## Installation
### 1. Clone the repository
```
git clone https://github.com/bashirhanafi/rag-sentence-transformers-flan.git
cd RAG
```

### 2. Install the dependencies
```pip install -r requirements.txt```

### 3. Running the API
```uvicorn model_with_generation:app --reload --host 0.0.0.0 --port 8000``` or 
```uvicorn model_without_generation:app --reload --host 0.0.0.0 --port 9000```

### 4. Accessing the API
```https://localhost:8000 ``` or ```https://localhost:9000```

## Example usage
    1. Go to the /ask endpoint in the Swagger interface.
    2. Click "Try it out".
    3. Enter your question in the q field.
    4. Click "Execute" to get the results.





