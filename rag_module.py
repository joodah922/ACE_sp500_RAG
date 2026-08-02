import os
import tempfile
from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

# 최신/구버전 호환용 import
try:
    from langchain.chains.combine_documents import create_stuff_documents_chain
    from langchain.chains import create_retrieval_chain
except ModuleNotFoundError:
    from langchain_classic.chains.combine_documents import create_stuff_documents_chain
    from langchain_classic.chains import create_retrieval_chain

def create_rag_chain(pdf_paths, chunk_size=400, chunk_overlap=100, k=3):
    if isinstance(pdf_paths, str):
        pdf_paths = [pdf_paths]

    documents = []
    for path in pdf_paths:
        try:
            loader = PyMuPDFLoader(path)
            docs = loader.load()
            # 파일 경로 대신 실제 파일 이름만 metadata['source']에 남기기 (경로가 너무 길게 나오는 것 방지)
            file_name = os.path.basename(path)
            for doc in docs:
                doc.metadata["source"] = file_name
            documents.extend(docs)
        except Exception as e:
            print(f"파일 로드 오류 ({path}): {e}")

    if not documents:
        raise ValueError("PDF 문서를 읽어올 수 없거나 내용이 비어 있습니다.")

    # 1. 청킹
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    splits = text_splitter.split_documents(documents)

    if not splits:
        raise ValueError("문서 청킹에 실패했습니다.")

    # 2. 임베딩 & Vector Store 생성
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(splits, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    # 3. 프롬프트 설정 (환각 방지 명시 및 한국어 답변)
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you do not know the answer or if the context does not contain enough information, "
        "simply say that you do not know. Do not try to make up an answer. "
        "Answer in Korean.\n\n"
        "Context:\n{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 4. LLM & Chain 구성
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 체인, 전체 청크 수, retriever(참고 문서 추출용) 함께 반환
    return rag_chain, len(splits), retriever