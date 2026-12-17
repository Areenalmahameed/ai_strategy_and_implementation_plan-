import os
import shutil
import time
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# 1. حذف قاعدة البيانات القديمة تلقائياً
if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")
    print("تم حذف قاعدة البيانات القديمة بنجاح.")

# 2. قراءة ملف الاستراتيجية الأردنية للذكاء الاصطناعي وتقسيمه
pdf_path = "data/ai_strategy_and_implementation_plan-_final.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(pages)
print(f"تم قراءة {len(pages)} صفحة، وتقسيمها إلى {len(chunks)} فقرة.")

# 3. حفظ الفقرات في قاعدة البيانات على دفعات
embeddings = OllamaEmbeddings(model="bge-m3")
vector_db = Chroma(embedding_function=embeddings, persist_directory="./chroma_db")

batch_size = 25
for i in range(0, len(chunks), batch_size):
    batch = chunks[i : i + batch_size]
    vector_db.add_documents(batch)
    print(f"تم حفظ {min(i + batch_size, len(chunks))} من أصل {len(chunks)} فقرة...")
    time.sleep(0.5)

print("\nتم بناء ذاكرة الاستراتيجية الأردنية للذكاء الاصطناعي بنجاح!")