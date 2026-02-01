import os
from dotenv import load_dotenv

load_dotenv()

class AppConfig:
    # API Keys
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    
    # Paths
    DATA_PATH = os.path.join(os.getcwd(), "data")
    CHROMA_DB_DIR = os.path.join(os.getcwd(), "chroma_db")
    
    # Models
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    LLM_MODEL = "gemini-1.5-flash"
    
    # Tuning Parameters
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    RETRIEVER_K = 10     # How many docs to fetch initially
    RERANK_TOP_N = 5     # How many to keep after re-ranking