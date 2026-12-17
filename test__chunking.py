from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# الخطوة 1: تحديد مكان الملف وتحميله
pdf_path = "data/ai_strategy_and_implementation_plan-_final"
loader = PyPDFLoader(pdf_path)

# قراءة كل صفحات الملف
pages = loader.load()
print(f"نجح التحميل الاستراتيجية الأردنية للذكاء الاصطناعي    : {len(pages)}")

# الخطوة 2: تجهيز أداة تقسيم النص (Chunker)
# chunk_size=500: حجم كل فقرة 500 حرف تقريباً
# chunk_overlap=50: تداخل 50 حرفاً بين الفقرات للحفاظ على ترابط المعنى
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# تنفيذ التقسيم على جميع الصفحات
chunks = text_splitter.split_documents(pages)
print(f"تم تقسيم الكتاب إلى {len(chunks)} فقرة صغيرة.")

# الخطوة 3: طباعة عينة (الفقرة رقم 5 مثلاً) لنفحص جودة اللغة العربية
print("\n--- عينة من النص العربي المستخرج ---")
print(chunks[5].page_content)
print(f"\nالمصدر: صفحة رقم {chunks[5].metadata['page'] + 1}")