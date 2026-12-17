import re
import unicodedata
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate

def normalize_arabic(text):
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ة", "ه", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"[^\w\s]", " ", text)
    words = [w[2:] if w.startswith("ال") and len(w) > 3 else w for w in text.split()]
    return " ".join(words)

# 1. تحميل ملف الاستراتيجية
pdf_path = "data/ai_strategy_and_implementation_plan-_final.pdf"
pages = PyPDFLoader(pdf_path).load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(pages)

normalized_chunks = [
    Document(
        page_content=normalize_arabic(doc.page_content),
        metadata={"original": Document(page_content=unicodedata.normalize('NFKC', doc.page_content), metadata=doc.metadata)}
    )
    for doc in chunks
]
bm25_retriever = BM25Retriever.from_documents(normalized_chunks)
bm25_retriever.k = 5

# 2. الاتصال بقاعدة البيانات والنموذج المحلي
embeddings = OllamaEmbeddings(model="bge-m3")
vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
vector_retriever = vector_db.as_retriever(search_kwargs={"k": 5})

llm = ChatOllama(model="qwen2.5:3b", temperature=0)
prompt = ChatPromptTemplate.from_template("""
أنت خبير في السياسات الرقمية والاستراتيجية الأردنية للذكاء الاصطناعي.
أجب عن سؤال المستخدم بدقة ووضوح بالاعتماد فقط على النصوص المرفقة أدناه.
إذا لم تجد الإجابة في النصوص المرفقة، قل بوضوح: "عذراً، لا تتوفر معلومة حول هذا السؤال في النص المرفق".

النصوص المرفقة:
{context}

السؤال: {question}
""")

# 3. دالة السؤال والجواب
def ask_strategy(question):
    print(f"\n==========================================")
    print(f"السؤال: {question}")

    bm25_results = bm25_retriever.invoke(normalize_arabic(question))
    bm25_docs = [res.metadata["original"] for res in bm25_results]
    vector_docs = vector_retriever.invoke(question)

    seen_texts = set()
    hybrid_docs = []
    for doc in bm25_docs + vector_docs:
        clean_text = unicodedata.normalize('NFKC', doc.page_content)
        if clean_text not in seen_texts:
            seen_texts.add(clean_text)
            doc.page_content = clean_text
            hybrid_docs.append(doc)

    context = "\n\n".join([doc.page_content for doc in hybrid_docs])
    chain = prompt | llm
    response = chain.invoke({"context": context, "question": question})

    print("\n--- الإجابة ---")
    print(response.content)

    print("\n--- المصادر (أرقام الصفحات) ---")
    unique_pages = sorted(set(doc.metadata['page'] + 1 for doc in hybrid_docs))
    for page in unique_pages:
        print(f"- صفحة {page}")

# 4. طرح أسئلة حقيقية من صلب الاستراتيجية الأردنية!
ask_strategy("ما هي الرؤية أو الأهداف الرئيسية للاستراتيجية الأردنية للذكاء الاصطناعي؟")
ask_strategy("ما هي القطاعات ذات الأولوية لتطبيق الذكاء الاصطناعي في الأردن؟")