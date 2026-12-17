import re
import unicodedata
import gradio as gr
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

# 1. تحميل الوثيقة وتجهيز البحث الهجين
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

# 2. دالة الدردشة للواجهة
def chat_with_strategy(message, history):
    bm25_results = bm25_retriever.invoke(normalize_arabic(message))
    bm25_docs = [res.metadata["original"] for res in bm25_results]
    vector_docs = vector_retriever.invoke(message)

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
    response = chain.invoke({"context": context, "question": message})

    unique_pages = sorted(set(doc.metadata['page'] + 1 for doc in hybrid_docs))
    sources = "، ".join([f"صفحة {p}" for p in unique_pages])

    return f"{response.content}\n\n---\n📚 **المصادر المسترجعة:** {sources}"

# 3. تنسيق التصميم والألوان (CSS)
custom_css = """
.gradio-container {
    max-width: 900px !important;
    margin: auto !important;
    direction: rtl;
    font-family: 'Segoe UI', Tahoma, sans-serif;
}
"""

# 4. بناء الواجهة الاحترافية
with gr.Blocks() as demo:
    gr.HTML("""
    <div style="text-align: center; padding: 22px; background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%); color: white; border-radius: 16px; margin-bottom: 16px; box-shadow: 0 4px 15px rgba(0,0,0,0.15);">
        <h1 style="margin: 0 0 14px 0; font-size: 25px; font-weight: bold;">المساعد الذكي للاستراتيجية الأردنية للذكاء الاصطناعي</h1>
        <div style="display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; font-size: 13px; direction: ltr;">
            <span style="background: rgba(16, 185, 129, 0.2); border: 1px solid #10b981; color: #6ee7b7; padding: 4px 14px; border-radius: 20px;">🔒 100% Offline</span>
            <span style="background: rgba(255, 255, 255, 0.12); padding: 4px 14px; border-radius: 20px;">🧠 Qwen 2.5 (3B)</span>
            <span style="background: rgba(255, 255, 255, 0.12); padding: 4px 14px; border-radius: 20px;">🔍 Hybrid Search (BM25 + Chroma)</span>
        </div>
    </div>
    """)

    gr.ChatInterface(
        fn=chat_with_strategy,
        examples=[
            "ما هي الرؤية أو الأهداف الرئيسية للاستراتيجية الأردنية للذكاء الاصطناعي؟",
            "ما هي القطاعات ذات الأولوية لتطبيق الذكاء الاصطناعي في الأردن؟",
            "ما هي التحديات التي تواجه تبني الذكاء الاصطناعي في القطاع العام؟"
        ]
    )

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
        css=custom_css
    )