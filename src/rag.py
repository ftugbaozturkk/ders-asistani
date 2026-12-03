from lingua import Language, LanguageDetectorBuilder

from src.llm_client import ask_llm
from src.vector_store import search
language_detector = LanguageDetectorBuilder.from_all_languages().build()


def has_non_turkish_segment(text: str) -> bool:
    segments = language_detector.detect_multiple_languages_of(text)
    return any(segment.language != Language.TURKISH for segment in segments)
# Bu değerden uzak (büyük) en iyi sonuç = kaynakta cevap yok sayılır.
# Başlangıç tahmini: test sonuçlarına göre ayarlayacağız.
MAX_DISTANCE = 0.55

NOT_FOUND_MESSAGE = "Bu soru için yüklenen ders materyallerinde yeterli bilgi bulamadım."

PROMPT_TEMPLATE = """Sen bir ders asistanısın. Aşağıdaki KAYNAKLAR'ı kullanarak soruyu Türkçe yanıtla.

Kurallar:
- Yalnızca KAYNAKLAR'daki bilgiye dayan. Kendi bilginden ekleme yapma.
- Cevap KAYNAKLAR'da yoksa sadece şunu yaz: "{not_found}"
- Cevabı kısa ve net tut.
- Yanıtın tamamını Türkçe yaz. Her cümleyi Türkçe tamamla.
- Kaynakta yabancı dilde bir açıklama varsa anlamını Türkçe anlat. Özel adlar, kısaltmalar ve formüller özgün biçiminde kalabilir.
KAYNAKLAR:
{context}

SORU: {question}

CEVAP:"""


def answer_question(
    question: str, top_k: int = 3, source_ids: list[str] | None = None
) -> dict:
    """Soruyu yanıtlar. {'answer', 'sources', 'found'} döndürür."""
    hits = search(question, top_k=top_k, source_ids=source_ids)

    # Koruma 1: en iyi sonuç bile çok uzaksa LLM'i çağırma.
    if not hits or hits[0]["distance"] > MAX_DISTANCE:
        return {"answer": NOT_FOUND_MESSAGE, "sources": hits, "found": False}

    context = "\n\n".join(f"[Sayfa {h['page']}]\n{h['text']}" for h in hits)
    prompt = PROMPT_TEMPLATE.format(
        not_found=NOT_FOUND_MESSAGE, context=context, question=question
    )
    answer = ask_llm(prompt).strip()

    if has_non_turkish_segment(answer):
        retry_prompt = (
            "Aşağıdaki yanıtı tamamen doğal Türkçeyle yeniden yaz. "
            "Yabancı dildeki kısımları Türkçeye çevir. "
            "Anlamı koru ve yeni bilgi ekleme. "
            "Yalnızca düzeltilmiş yanıtı yaz.\n\n"
            f"{answer}"
        )
        answer = ask_llm(retry_prompt).strip()

        if has_non_turkish_segment(answer):
            return {
                "answer": "Tamamen Türkçe bir yanıt oluşturamadım. Soruyu yeniden sormayı dene.",
                "sources": [],
                "found": False,
            }

    found = NOT_FOUND_MESSAGE not in answer
    return {"answer": answer, "sources": hits, "found": found}