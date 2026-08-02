import os
import time
from typing import List, Tuple
from dotenv import load_dotenv

import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. 페이지 설정
st.set_page_config(page_title="ACE 미국S&P500 ETF RAG Assistant", page_icon="📈", layout="wide")

# 환경 변수 로드
load_dotenv()

# 2. RAG 파이프라인 클래스 (할루시네이션 방지를 위해 temperature=0.0 고정)
class RAGPipeline:
    def __init__(self, model_name="gpt-4o"):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.llm = ChatOpenAI(model=model_name, temperature=0.0)
        self.vector_store = None
        self.retriever = None
        self.chain = None

    def update_llm_settings(self, model_name: str = "gpt-4o"):
        self.llm = ChatOpenAI(model=model_name, temperature=0.0)

    def process_documents(self, file_paths: List[str], chunk_size: int = 500, chunk_overlap: int = 50):
        documents = []
        for path in file_paths:
            try:
                loader = PyPDFLoader(path)
                docs = loader.load()
                
                file_name = os.path.basename(path)
                for doc in docs:
                    doc.metadata["source_name"] = file_name
                    if "page" in doc.metadata:
                        doc.metadata["page_label"] = doc.metadata["page"] + 1
                documents.extend(docs)
            except Exception as e:
                raise RuntimeError(f"파일 '{os.path.basename(path)}' 로딩 실패: {str(e)}")

        if not documents:
            raise ValueError("PDF에서 텍스트를 읽어오지 못했습니다.")

        # [수정] 표(Table)나 문단이 깨지지 않도록 separators 보완
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n\n", "\n\n", "\n", " ", ""]
        )
        split_docs = text_splitter.split_documents(documents)
        self.vector_store = FAISS.from_documents(split_docs, self.embeddings)
        return len(split_docs)

    def setup_retriever(self, k: int = 4, user_level: str = "초급"):
        if not self.vector_store:
            raise ValueError("Vector Store가 생성되지 않았습니다.")

        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

        # 모드별 미응답 가이드
        if user_level == "초급":
            fallback_advice = (
                "If the answer is NOT in the Context and cannot be logically inferred, state politely that you cannot find the answer. "
                "Then recommend: '현재 [초급 모드]를 사용 중이십니다. [중급 모드]로 변경하여 검색 범위를 넓혀보세요.'"
            )
        elif user_level == "중급":
            fallback_advice = (
                "If the answer is NOT in the Context and cannot be logically inferred, state politely that you cannot find the answer. "
                "Then recommend: '현재 [중급 모드]를 사용 중이십니다. [고급 모드]로 전환 후 Chunk Size 및 Top K 파라미터를 직접 상향 조절해보세요.'"
            )
        else:
            fallback_advice = (
                "If the answer is NOT in the Context and cannot be logically inferred, state politely that you cannot find the answer. "
                "Then recommend: '현재 [고급 모드]입니다. Top K 값을 높이거나 Chunk Overlap을 늘려보세요.'"
            )

        # ✨ [개선된 프롬프트] 상식적 금융 논리 추론 및 명확한 존재/포함 여부 지침 추가
        system_prompt = (
            "You are an expert AI financial analyst assistant for retail investors.\n"
            "Answer the user's question accurately using the provided Context and sound financial logic.\n\n"
            "[Strict Hallucination Policy]\n"
            "- Do not invent facts or numbers that contradict the Context.\n\n"
            "[Existence / Inclusion & Logical Reasoning Queries (e.g., 'Is Samsung / TSMC / Toyota included?')]\n"
            "1. If the user asks whether a specific stock, company, or asset is included:\n"
            "   - Check the Context for the product's underlying index or investment universe (e.g., US S&P500 Index).\n"
            "   - If the queried entity (e.g., Samsung Electronics, TSMC, Toyota) fundamentally falls outside this investment universe (e.g., non-US companies), clearly state that it is NOT included and explain the logical reason concisely (e.g., 'ACE 미국S&P500 ETF는 미국 증시에 상장된 대형주 500개 기업에 투자하는 상품이므로, [기업명]은(는) 포함되지 않습니다.').\n"
            "   - Always deliver a direct conclusion first (e.g., '포함되어 있지 않습니다' or '포함되어 있습니다').\n\n"
            "[Comparative & Analytical Queries]\n"
            "1. When comparing two documents/sections/concepts:\n"
            "   - Extract factual information for both from Context.\n"
            "   - Compare them actively and determine whether they are identical, similar, or different.\n"
            "   - Explain reasons clearly based on facts.\n"
            "2. If information is missing and cannot be logically inferred, explicitly state what is missing.\n\n"
            f"[Fallback Policy]\n{fallback_advice}\n\n"
            "Respond in professional, natural Korean.\n\n"
            "Context:\n{context}"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{question}")
        ])

        def format_docs(docs):
            formatted_chunks = []
            for doc in docs:
                source = doc.metadata.get("source_name", "Unknown Document")
                page = doc.metadata.get("page_label", "Unknown Page")
                content = doc.page_content.strip()
                formatted_chunks.append(f"[출처: {source} (p.{page})]\n{content}")
            return "\n\n---\n\n".join(formatted_chunks)

        self.chain = (
            {
                "context": self.retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | self.llm
            | StrOutputParser()
        )

    def answer_question(self, question: str) -> Tuple[str, List[dict], float]:
        if not self.chain or not self.retriever:
            raise ValueError("RAG Chain이 초기화되지 않았습니다.")

        start_time = time.time()
        
        try:
            response = self.chain.invoke(question)
            retrieved_docs = self.retriever.invoke(question)
        except Exception as e:
            raise RuntimeError(f"OpenAI API 오류: {str(e)}")

        end_time = time.time()
        latency = round(end_time - start_time, 2)

        sources = []
        for doc in retrieved_docs:
            sources.append({
                "source": doc.metadata.get("source_name", "알 수 없음"),
                "page": doc.metadata.get("page_label", "-"),
                "content": doc.page_content[:150] + "..."
            })

        return response, sources, latency

# 3. 세션 초기화
if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed" not in st.session_state:
    st.session_state.processed = False

# 4. 사이드바 UI
st.title("📈 ACE S&P500 RAG Assistant")

with st.sidebar:
    st.header("⚙️ 난이도 모드 설정")
    
    user_level = st.radio("사용자 모드 선택", ["초급", "중급", "고급"], index=0)
    
    # 초급 & 중급: 자동 할당 구조
    if user_level == "초급":
        chunk_size = 500
        chunk_overlap = 50
        top_k = 3
        st.info("💡 **초급 모드**: 입문자용 기본 파라미터가 자동으로 설정됩니다.")
        
    elif user_level == "중급":
        chunk_size = 800
        chunk_overlap = 100
        top_k = 5
        st.info("💡 **중급 모드**: 더 넓은 문맥을 파악하도록 확장된 파라미터가 자동 적용됩니다.")
        
    # 고급: 주요 파라미터 수동 조절
    else:  
        st.subheader("🛠️ 수동 파라미터 설정")
        chunk_size = st.number_input("Chunk Size", value=500, step=50)
        chunk_overlap = st.number_input("Chunk Overlap", value=50, step=10)
        top_k = st.number_input("Top K (참조 문단 수)", value=4, min_value=1, max_value=20)
        st.info("💡 **고급 모드**: 청크 크기와 참조 문단 수를 직접 설정합니다.")

    st.divider()
    st.header("📄 문서 업로드")
    uploaded_files = st.file_uploader("PDF 문서를 업로드하세요 (복수 가능)", type=["pdf"], accept_multiple_files=True)
    
    if st.button("문서 학습 및 반영"):
        if uploaded_files:
            try:
                with st.spinner("PDF 문서 읽는 중..."):
                    os.makedirs("./temp_docs", exist_ok=True)
                    file_paths = []
                    for file in uploaded_files:
                        path = os.path.join("./temp_docs", file.name)
                        with open(path, "wb") as f:
                            f.write(file.getbuffer())
                        file_paths.append(path)
                    
                    st.session_state.rag.update_llm_settings("gpt-4o")
                    chunks_count = st.session_state.rag.process_documents(file_paths, chunk_size, chunk_overlap)
                    st.session_state.rag.setup_retriever(k=top_k, user_level=user_level)
                    st.session_state.processed = True
                    st.success(f"학습 완료! ({chunks_count}개 청크 생성됨)")
            except Exception as e:
                st.error(f"⚠️ 에러 발생: {str(e)}")
        else:
            st.warning("PDF 파일을 선택해주세요.")

# 5. 메인 대화 화면
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("질문을 입력하세요..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not st.session_state.processed:
            response_text = "⚠️ 왼쪽 사이드바에서 PDF 문서를 업로드하고 [문서 학습 및 반영] 버튼을 클릭해 주세요!"
            st.markdown(response_text)
            st.session_state.messages.append({"role": "assistant", "content": response_text})
        else:
            try:
                with st.spinner("문서 비교 분석 및 답변 생성 중..."):
                    # ✨ [핵심 변경] 질문을 처리하는 시점에 현재 사이드바 모드와 Top-K 값을 즉시 동적 갱신!
                    st.session_state.rag.setup_retriever(k=top_k, user_level=user_level)
                    
                    ans, sources, latency = st.session_state.rag.answer_question(question)
                    
                    st.markdown(ans)
                    
                    with st.expander(f"🔍 참조 출처 보기 ({latency}초 소요 / Top-{top_k} 검색)"):
                        for src in sources:
                            st.caption(f"**📄 {src['source']} (p.{src['page']})**")
                            st.text(src['content'])
                    
                    st.session_state.messages.append({"role": "assistant", "content": ans})
            except Exception as e:
                error_msg = f"❌ 오류 발생: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})