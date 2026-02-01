import sys
import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader, WebBaseLoader
# ✅ Correct Import for Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from src.logger import get_logger
from src.exception import CustomException
from src.config import AppConfig

logger = get_logger("DataIngestion")

class DataIngestion:
    def __init__(self):
        self.data_path = AppConfig.DATA_PATH

    def load_documents(self, urls: List[str] = None) -> List[Document]:
        docs = []
        try:
            # 1. Load Local Files
            if os.path.exists(self.data_path):
                logger.info("Loading local PDFs...")
                pdf_loader = DirectoryLoader(self.data_path, glob="*.pdf", loader_cls=PyPDFLoader)
                docs.extend(pdf_loader.load())
                
                logger.info("Loading local Text files...")
                txt_loader = DirectoryLoader(self.data_path, glob="*.txt", loader_cls=TextLoader)
                docs.extend(txt_loader.load())
            
            # 2. Load URLs (if provided)
            if urls and len(urls) > 0:
                logger.info(f"Loading {len(urls)} URLs...")
                web_loader = WebBaseLoader(urls)
                docs.extend(web_loader.load())

            return docs
        except Exception as e:
            raise CustomException(e, sys)

    def split_documents(self, documents: List[Document]) -> List[Document]:
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=AppConfig.CHUNK_SIZE,
                chunk_overlap=AppConfig.CHUNK_OVERLAP,
                separators=["\n\n", "\n", " ", ""]
            )
            chunks = text_splitter.split_documents(documents)
            logger.info(f"Split {len(documents)} docs into {len(chunks)} chunks.")
            return chunks
        except Exception as e:
            raise CustomException(e, sys)

    def initiate(self, urls: List[str] = None):
        docs = self.load_documents(urls)
        chunks = self.split_documents(docs)
        return chunks