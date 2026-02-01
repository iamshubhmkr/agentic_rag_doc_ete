import sys
from typing import List, TypedDict
from langgraph.graph import END, StateGraph
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from src.logger import get_logger
from src.config import AppConfig

logger = get_logger("RAG_Graph")

class GraphState(TypedDict):
    question: str
    documents: List[object]
    generation: str
    search_count: int

class AgenticRAG:
    def __init__(self, retriever):
        self.retriever = retriever
        # Using Gemini 1.5 Flash
        self.llm = ChatGoogleGenerativeAI(
            model=AppConfig.LLM_MODEL, 
            temperature=0,
            google_api_key=AppConfig.GOOGLE_API_KEY
        )

    def retrieve(self, state):
        logger.info("---RETRIEVE---")
        question = state["question"]
        documents = self.retriever.invoke(question)
        return {"documents": documents, "question": question}

    def grade_documents(self, state):
        logger.info("---GRADE---")
        question = state["question"]
        documents = state["documents"]
        
        prompt = PromptTemplate(
            template="""You are a grader. 
            Document: {document} 
            Question: {question} 
            Is the document relevant? Return 'yes' or 'no'.""",
            input_variables=["question", "document"]
        )
        grader = prompt | self.llm | StrOutputParser()
        
        filtered_docs = []
        for d in documents:
            score = grader.invoke({"question": question, "document": d.page_content})
            if "yes" in score.lower():
                filtered_docs.append(d)
                
        return {"documents": filtered_docs, "question": question}

    def transform_query(self, state):
        logger.info("---TRANSFORM QUERY---")
        question = state["question"]
        prompt = PromptTemplate(
            template="Generate a better search query for: {question}",
            input_variables=["question"]
        )
        chain = prompt | self.llm | StrOutputParser()
        better_q = chain.invoke({"question": question})
        return {"question": better_q, "search_count": state.get("search_count", 0) + 1}

    def generate(self, state):
        logger.info("---GENERATE---")
        question = state["question"]
        documents = state["documents"]
        prompt = PromptTemplate(
            template="Context: {context} \n Question: {question} \n Answer:",
            input_variables=["context", "question"]
        )
        chain = prompt | self.llm | StrOutputParser()
        generation = chain.invoke({"context": documents, "question": question})
        return {"generation": generation}

    def decide_to_generate(self, state):
        if not state["documents"]:
            # If search loop count > 3, stop trying and just answer
            if state.get("search_count", 0) >= 3:
                return "generate"
            return "transform_query"
        return "generate"

    def build(self):
        workflow = StateGraph(GraphState)
        workflow.add_node("retrieve", self.retrieve)
        workflow.add_node("grade", self.grade_documents)
        workflow.add_node("transform", self.transform_query)
        workflow.add_node("generate", self.generate)

        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "grade")
        workflow.add_conditional_edges("grade", self.decide_to_generate, 
                                     {"transform_query": "transform", "generate": "generate"})
        workflow.add_edge("transform", "retrieve")
        workflow.add_edge("generate", END)
        
        return workflow.compile()