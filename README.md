---
title: Arabic Study RAG Assistant
emoji: 🎓
sdk: gradio
app_file: app.py
pinned: false
---

# Arabic Study RAG Assistant | مساعد دراسي عربي

> يجاوب بالعربي من ملفاتك فقط، ومع كل إجابة اسم الملف ورقم الصفحة.
> Answers in Arabic from your files only, with file name and page for every answer.

## المشكلة | The problem
الطلاب والباحثون يتشتتون عند البحث في ملفات دراسية متعددة، والنماذج العامة قد تهلوس أو تجيب من بره المنهج. هذا المساعد يلتزم بالمستندات المرفوعة ويذكر اسم الملف ورقم الصفحة أو يرفض بوضوح عند عدم وجود المعلومة.

## المعمارية | Architecture
المستندات ➜ تنضيف ➜ تقسيم ➜ Embeddings ➜ Chroma
السؤال ➜ ذاكرة (إعادة صياغة) ➜ Router ➜ RAG | تلخيص | دردشة | رفض ➜ إجابة + مصادر
                                   ↘ وضع Agent بأدوات | Agent mode with tools

## النتائج | Results
| Experiment | retrieval_hit | judge_correct | refusal_acc | avg_latency_s |
|---|---:|---:|---:|---:|
| baseline | 1.000 | 1.000 | 1.0 | 6.51 |
| small_chunks | 1.000 | 1.000 | 1.0 | 7.68 |
| no_mmr_k6 | 1.000 | 1.000 | 1.0 | 7.62 |
| agent_mode | 0.882 | 0.875 | 1.0 | 5.34 |

**أهم اكتشاف | Key finding:** مسار `chain` حقق دقة أعلى (`1.000` استرجاع وحكم) مقارنة بـ `agent_mode` (`0.882` و`0.875`)، بينما حافظ كلاهما على دقة رفض `1.0` للأسئلة خارج النطاق.

## القيود بصراحة | Honest limitations
- PDF العربي الممسوح ضوئياً محتاج OCR.
- الـ LLM كحكم ممكن يتحيّز أو يتأثر بحدود الطلبات.
- حدود الـ API المجاني والتخزين المؤقت على Spaces عند إعادة التشغيل.

## التشغيل | Run
1. `pip install -r requirements.txt`
2. انسخ `.env.example` إلى `.env` وضع `GOOGLE_API_KEY`.
3. شغّل التطبيق: `python app.py`

## المستخدمون | Users
- تم اختباره محلياً ومقارنة أوضاعه؛ جاري مشاركته مع المستخدمين لجمع الملاحظات.

### 🚀 النشر على Hugging Face Spaces | Deploying to Hugging Face Spaces
1. أنشئ Space جديد بنوع **Gradio**.
2. ارفع الكود و`requirements.txt` و`README.md`.
3. ضع المفتاح في **Settings ➜ Secrets** باسم `GOOGLE_API_KEY`.
4. استخدم مستندات ديمو **ملكك أو مفتوحة الترخيص** فقط.
