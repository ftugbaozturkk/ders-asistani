import json
import re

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
    question: str,
    top_k: int = 3,
    source_ids: list[str] | None = None,
    previous_question: str | None = None,
    previous_answer: str | None = None,
) -> dict:
    """Soruyu yanıtlar. {'answer', 'sources', 'found'} döndürür."""
    normalized_question = question.strip().casefold().replace("\u0307", "")
    short_question = " ".join(normalized_question.strip(" ?.!\u201c\u201d\u0022").split())
    metric = re.fullmatch(
        r"(oran\u0131|y\u00fczdesi|de\u011feri|s\u00fcresi|sonucu) (?:nedir|ka\u00e7|ka\u00e7t\u0131r)",
        short_question,
    )
    if metric:
        return {
            "answer": f"Hangi {metric[1]} sordu\u011funu belirtir misin?",
            "sources": [],
            "found": False,
        }
    is_follow_up = previous_question and re.match(
        r"^(?:peki|bunun|buna|bunu|bunlar\u0131n|onun|ona|onu)\b", normalized_question
    )
    search_query = question
    if is_follow_up:
        search_query = " ".join(part for part in (question, previous_answer, previous_question) if part)
    hits = search(search_query, top_k=top_k, source_ids=source_ids)

    # Koruma 1: en iyi sonuç bile çok uzaksa LLM'i çağırma.
    if not hits or hits[0]["distance"] > MAX_DISTANCE:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "found": False}

    evidence = []
    for hit in hits:
        for excerpt in re.split(r"(?<=[.!?])\s+|(?=\u2022)", hit["text"]):
            excerpt = " ".join(excerpt.split())
            if excerpt and excerpt != "\u2022":
                evidence.append({**hit, "text": excerpt})

    if not evidence:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "found": False}
    context = "\n".join(
        f"[Kaynak {index}, sayfa {item['page']}] {item['text']}"
        for index, item in enumerate(evidence, start=1)
    )
    prompt = PROMPT_TEMPLATE.format(
        not_found=NOT_FOUND_MESSAGE, context=context, question=question
    )
    if is_follow_up:
        prompt += (
            f"\nÖnceki soru: {previous_question}\n"
            f"Önceki kaynaklı yanıt: {previous_answer or '(yok)'}\n"
            "Bu bağlamdan güncel sorudaki zamirin hangi varlığa işaret ettiğini anla. "
            "Sorulan bilgileri tek tek belirt. Cevabı yalnızca PDF kaynaklarına dayandır."
        )
    prompt += (
        "\nYan\u0131t\u0131 cevap alan\u0131na yaz. dayanaklar listesine yaln\u0131zca cevab\u0131 do\u011frudan "
        "destekleyen par\u00e7alar\u0131n numaralar\u0131n\u0131 yaz. Tam al\u0131nt\u0131y\u0131 yeniden yazma. "
        "Cevap kaynaklarda yoksa dayanaklar\u0131 bo\u015f b\u0131rak."
    )
    schema = {
        "type": "object",
        "properties": {
            "cevap": {"type": "string"},
            "dayanaklar": {
                "type": "array",
                "items": {"type": "integer", "minimum": 1, "maximum": len(evidence)},
                "maxItems": 2,
            },
        },
        "required": ["cevap", "dayanaklar"],
    }
    try:
        result = json.loads(ask_llm(prompt, json_schema=schema, temperature=0.0))
    except json.JSONDecodeError:
        result = {}
    if not isinstance(result, dict):
        result = {}
    answer = result.get("cevap")
    if not isinstance(answer, str) or not answer.strip() or NOT_FOUND_MESSAGE in answer:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "found": False}

    sources = []
    seen = set()
    citations = result.get("dayanaklar")
    for index in citations if isinstance(citations, list) else []:
        if type(index) is not int or not 1 <= index <= len(evidence) or index in seen:
            continue
        seen.add(index)
        sources.append(evidence[index - 1])
        if len(sources) == 2:
            break

    if not sources:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "found": False}
    answer = answer.strip()

    if has_non_turkish_segment(answer):
        retry_prompt = (
            "Aşağıdaki yanıtı tamamen doğal Türkçeyle yeniden yaz. "
            "Yabancı dildeki kısımları Türkçeye çevir. "
            "Anlamı koru ve yeni bilgi ekleme. "
            "Yalnızca düzeltilmiş yanıtı yaz.\n\n"
            f"Soru: {question}\n"
            f"Yanıt: {answer}\n"
            "PDF dayanakları:\n"
            + "\n".join(item["text"] for item in sources)
        )
        answer = ask_llm(retry_prompt).strip()

        if not answer or has_non_turkish_segment(answer):
            return {
                "answer": "Türkçe yanıt oluşturamadım. PDF’deki ilgili alıntı aşağıda.",
                "sources": sources,
                "found": True,
            }

    found = NOT_FOUND_MESSAGE not in answer
    return {"answer": answer, "sources": sources if found else [], "found": found}