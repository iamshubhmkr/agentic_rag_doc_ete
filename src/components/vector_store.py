import sys
# 1. Embeddings & Storage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# 2. Keyword Search
from langchain_community.retrievers import BM25Retriever

# 3. Hybrid & Compression (Standard Imports)
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker

# 4. Cross Encoder Model
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from src.logger import get_logger
from src.exception import CustomException
from src.config import AppConfig

logger = get_logger("VectorStore")

class HybridVectorStore:
    def __init__(self):
        # Uses Local CPU Model (Free)
        self.embeddings = HuggingFaceEmbeddings(model_name=AppConfig.EMBEDDING_MODEL)

    def create_pipeline(self, chunks):
        try:
            logger.info("Initializing Hybrid Retrieval Pipeline...")

            # A. Dense Retriever (ChromaDB + MMR)
            vectorstore = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                collection_name="agentic_rag",
                persist_directory=AppConfig.CHROMA_DB_DIR
            )
            dense_retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={"k": AppConfig.RETRIEVER_K}
            )

            # B. Sparse Retriever (BM25 Keyword Search)
            sparse_retriever = BM25Retriever.from_documents(chunks)
            sparse_retriever.k = AppConfig.RETRIEVER_K

            # C. Ensemble Retriever (Hybrid: 50% Dense / 50% Sparse)
            ensemble_retriever = EnsembleRetriever(
                retrievers=[sparse_retriever, dense_retriever],
                weights=[0.5, 0.5]
            )

            # D. Re-Ranking (Cross Encoder)
            logger.info("Loading Cross-Encoder Model...")
            model = HuggingFaceCrossEncoder(model_name=AppConfig.CROSS_ENCODER_MODEL)
            compressor = CrossEncoderReranker(model=model, top_n=AppConfig.RERANK_TOP_N)

            final_retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=ensemble_retriever
            )
            
            return final_retriever

        except Exception as e:
            raise CustomException(e, sys)