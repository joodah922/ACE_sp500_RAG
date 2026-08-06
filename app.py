import os
import shutil
import logging
import time
import streamlit as st
from dotenv import load_dotenv

# ==========================================
# API 키 로드 (로컬 .env 및 Streamlit Cloud Secrets 안전 지원)
# ==========================================
load_dotenv()

try:
    if "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except Exception:
    pass  # 로컬에 secrets.toml이 없어도 .env의 키를 사용하도록 예외 처리

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate

# ==========================================
# 0. 로깅 설정 (개발자용 백엔드 에러 로그)
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

# Page Configuration
st.set_page_config(
    page_title="ACE S&P500 RAG 어시스턴트",
    page_icon="📈",
    layout="wide"
)

st.title("📈 ACE S&P500 RAG 어시스턴트")
st.caption("ACE 미국S&P500 ETF 투자설명서 기반 맞춤형 AI 질의응답 서비스")

# ==========================================
# 1. Session State 초기화
# ==========================================
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "learned_config" not in st.session_state:
    st.session_state.learned_config = None

# ==========================================
# 2. 사이드바 UI 및 설정
# ==========================================
with st.sidebar:
    st.header("⚙️ 검색 모드 및 문서 설정")
    
    # 난이도 모드 선택
    mode = st.radio(
        "사용자 난이도 모드 선택",
        ["초급", "중급", "고급"],
        help="답변의 정밀도 및 분석 깊이를 설정합니다."
    )
    
    # 용어 설명 가이드 (초보자 배려)
    with st.expander("💡 '청크'와 'Top-K'가 무엇인가요?"):
        st.markdown("""
        - **청크(Chunk)**: 긴 PDF 문서를 잘라낸 작은 조각입니다. 조각이 작을수록 핀포인트 검색에 유리합니다.
        - **Top-K**: 질문과 가장 유사한 문서 조각을 몇 개까지 가져와서 참고할지 결정하는 개수입니다.
        """)

    # 모드별 파라미터 자동/수동 설정
    if mode == "초급":
        chunk_size = 1000
        chunk_overlap = 100
        top_k = 3
        st.info("🟢 **초급 모드**: 넓은 문맥 중심 탐색 (청크: 1000자 / Top-K: 3개)")
    elif mode == "중급":
        chunk_size = 500
        chunk_overlap = 50
        top_k = 5
        st.info("🟡 **중급 모드**: 세밀한 조각 탐색 (청크: 500자 / Top-K: 5개)")
    else:  # 고급
        st.warning("🔴 **고급 모드**: 수동 파라미터 조절")
        chunk_size = st.slider("청크 크기 (Chunk Size)", 200, 2000, 600, 50, help="문서를 잘라낼 글자 수입니다.")
        chunk_overlap = st.slider("청크 중복 (Chunk Overlap)", 0, 300, 50, 10, help="잘라낸 조각 간 겹치는 글자 수입니다.")
        top_k = st.slider("검색 문서 개수 (Top-K)", 1, 10, 5, 1, help="참고할 문서 조각의 개수입니다.")

    st.caption("⚠️ **모드나 청크 설정을 변경하신 후에는 반드시 아래 '문서 학습 및 반영' 버튼을 다시 눌러주셔야 변경 사항이 적용됩니다.**")
    st.divider()

    # 다중 PDF 업로드 지원 (accept_multiple_files=True)
    uploaded_files = st.file_uploader(
        "PDF 문서 업로드 (여러 파일 동시 선택 가능)", 
        type=["pdf"], 
        accept_multiple_files=True
    )
    process_button = st.button("📚 문서 학습 및 반영", use_container_width=True)

# ==========================================
# 3. 문서 학습 및 재임베딩 로직 (버튼 클릭시에만 기존 DB 완전 삭제 후 1회 재구성)
# ==========================================
TEMP_DIR = "./temp_docs"

if process_button:
    if not uploaded_files:
        st.sidebar.error("학습시킬 PDF 파일을 먼저 업로드해 주세요.")
    else:
        # 기존 저장소 완전히 초기화 (기존 문서 기록 즉시 삭제)
        st.session_state.vector_store = None
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR, ignore_errors=True)
        os.makedirs(TEMP_DIR, exist_ok=True)
        
        try:
            with st.spinner("업로드한 문서들을 읽고 새로 변환하는 중입니다..."):
                all_docs = []
                
                # 업로드된 모든 PDF 파일을 순회하며 파일 저장 및 로드
                for uploaded_file in uploaded_files:
                    temp_file_path = os.path.join(TEMP_DIR, uploaded_file.name)
                    with open(temp_file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    loader = PyPDFLoader(temp_file_path)
                    all_docs.extend(loader.load())
                
                # 업로드된 문서들 통합 청킹
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap
                )
                chunks = text_splitter.split_documents(all_docs)
                
                # 새 임베딩 생성 및 벡터스토어 할당 (단 1회 실행)
                embeddings = OpenAIEmbeddings()
                vector_store = FAISS.from_documents(chunks, embeddings)
                
                # 세션 상태에 저장
                st.session_state.vector_store = vector_store
                st.session_state.learned_config = {
                    "mode": mode,
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "top_k": top_k
                }
                
                st.sidebar.success(f"새로운 문서 학습 완료! ({len(uploaded_files)}개 파일 / {len(chunks)}개 청크 생성됨)")

        except Exception as e:
            logging.error(f"문서 학습 중 오류 발생: {str(e)}", exc_info=True)
            st.sidebar.error("문서 학습 중 일시적인 오류가 발생했습니다. 다시 시도해 주세요.")
        
        finally:
            # 윈도우 파일 잠금 예외 안전 처리
            if os.path.exists(TEMP_DIR):
                shutil.rmtree(TEMP_DIR, ignore_errors=True)

# ==========================================
# 4. 프롬프트 및 LLM 체인 설정
# ==========================================
PROMPT_TEMPLATE = """
당신은 'ACE 미국S&P500 ETF' 전문 투자 어시스턴트입니다.
아래 주어진 [참고 문서 내용]을 바탕으로 사용자의 질문에 정확하게 답변하세요.

[답변 작성 원칙 및 우선순위]
1. **1순위 (문서 최우선)**: 질문에 대한 직접적인 답이 [참고 문서 내용]에 존재한다면, 오직 문서 내용만을 근거로 명확히 답변하세요.
2. **2순위 (논리적 추론 허용)**: 질문이 특정 기업(예: 삼성전자, TSMC, 토요타 등)이나 종목의 ETF 포함 여부에 관한 것일 때, 문서에 직접 언급이 없더라도 S&P500 지수의 기본 정의(미국 상장 대형주 500개)를 활용해 논리적으로 답하세요.
   - 단, 이 경우에는 반드시 답변 초반에 **"문서에 직접 명시되지는 않았으나,"**라는 단서를 명확히 기재해야 합니다.
3. **3순위 (Fallback & 모드 전환 유도)**:
   - 문서 데이터로 알 수 없고, 2순위 논리 추론도 불가능한 질문이거나 근거가 전혀 부족한 경우에는 환각(거짓 정보)을 지어내지 말고 솔직하게 "해당 내용은 준비된 문서에서 찾을 수 없습니다."라고 답변하세요.

[모드 전환 유도 규칙 (답변을 찾지 못해 3순위 답변을 할 때만 적용)]
현재 사용자의 설정 모드는 **'{current_mode}'** 입니다. 답변을 찾지 못했을 때는 반드시 아래 지정된 팁 문구 중 **현재 모드('{current_mode}')에 맞춰 지정된 문장 1개만** 답변 맨 마지막 줄에 그대로 포함하세요.

- 현재 모드가 '초급'인 경우 반드시 이 문구 출력 ➔ "💡 **팁**: [중급 모드]로 전환하여 문서를 더 촘촘히 분할한 후 '문서 학습 및 반영'을 눌러 다시 시도해보세요."
- 현재 모드가 '중급'인 경우 반드시 이 문구 출력 ➔ "💡 **팁**: [고급 모드]로 전환하여 청크 크기(Chunk Size)를 줄이거나 검색 개수(Top-K)를 늘린 후 다시 학습시켜 시도해보세요."
- 현재 모드가 '고급'인 경우 반드시 이 문구 출력 ➔ "💡 **팁**: 검색 개수(Top-K)를 더 늘리거나, 질문 키워드를 바꿔서 다시 검색해보세요."

[참고 문서 내용]
{context}

[사용자 질문]
{question}

[답변]
"""

prompt_tag = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question", "current_mode"]
)
llm = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)

# ==========================================
# 5. 채팅 UI 및 질의응답 실행
# ==========================================
# 이전 대화 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg and msg["sources"]:
            with st.expander("🔍 검색된 근거 문서 (출처) 보기"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.caption(f"**[조각 {idx}]** 파일: {src['source']} | 페이지: {src['page']}p | 거리 점수: {src['score']:.4f}")
                    st.text(src['page_content'][:200] + "...")

# 사용자 입력 받기
if user_input := st.chat_input("ACE 미국S&P500 ETF에 대해 궁금한 점을 물어보세요!"):
    # 사용자 메시지 표시
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 답변 생성 프로세스
    with st.chat_message("assistant"):
        if st.session_state.vector_store is None:
            no_doc_msg = "PDF 문서를 먼저 업로드하고 사이드바의 **'문서 학습 및 반영'** 버튼을 클릭해 주세요!"
            st.warning(no_doc_msg)
            st.session_state.messages.append({"role": "assistant", "content": no_doc_msg})
        else:
            try:
                start_time = time.time()
                current_mode = st.session_state.learned_config["mode"]
                current_top_k = st.session_state.learned_config["top_k"]

                # 단 1회만 similarity_search_with_score 실행 (중복 임베딩 검색 방지)
                docs_and_scores = st.session_state.vector_store.similarity_search_with_score(
                    user_input, k=current_top_k
                )

                context_texts = []
                sources_info = []

                for doc, score in docs_and_scores:
                    context_texts.append(doc.page_content)
                    sources_info.append({
                        "source": doc.metadata.get("source", "PDF 문서"),
                        "page": doc.metadata.get("page", 0) + 1,
                        "score": score,
                        "page_content": doc.page_content
                    })

                formatted_context = "\n\n---\n\n".join(context_texts)

                # LLM 체인 실행
                chain = prompt_tag | llm
                response = chain.invoke({
                    "context": formatted_context,
                    "question": user_input,
                    "current_mode": current_mode
                })
                
                answer_text = response.content
                elapsed_time = time.time() - start_time

                # 답변 출력
                st.markdown(answer_text)
                st.caption(f"⏱️ 소요시간: {elapsed_time:.2f}초 | 참고 청크: {len(sources_info)}개")

                # 출처 표기 (재검색 없이 기존 정보 활용)
                with st.expander("🔍 검색된 근거 문서 (출처) 보기"):
                    for idx, src in enumerate(sources_info, 1):
                        st.caption(f"**[조각 {idx}]** 파일: {src['source']} | 페이지: {src['page']}p | L2 거리 점수: {src['score']:.4f}")
                        st.text(src['page_content'][:200] + "...")

                # 대화 기록 저장
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources_info
                })

            except Exception as e:
                # 에러 화면 노출 감추기
                logging.error(f"질의응답 처리 중 예외 발생: {str(e)}", exc_info=True)
                st.error("일시적인 오류가 발생했습니다. 잠시 후 다시 시도해 주세요.")