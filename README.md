# Ders Asistanı (RAG)

Ders PDF'lerinden soru yanıtlayan, tamamen yerel ve ücretsiz çalışan RAG prototipi.

## Gereksinimler
- Python 3.11
- [Ollama](https://ollama.com/download) (uygulama arka planda açık olmalı)

## Kurulum
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull bge-m3
```
İlk model indirmeleri toplam yaklaşık 6 GB, sadece bir kez internet gerekir.

## Kullanım
### Streamlit arayüzü
```powershell
streamlit run app.py
```
1. Bir veya daha fazla metin tabanlı PDF yükle.
2. **PDF'leri İşle** ile belgeleri soru-cevap aramasına hazırla.
3. **Sohbet ve quiz için PDF seç** alanından bir veya daha fazla belge seç.
   Başlangıçta yüklenen belgelerin tamamı seçilidir. Sohbet ve quiz aynı seçimi kullanır.
4. Sohbette sorunu yaz. Yanıtın dayanaklarında dosya adı, sayfa ve kaynak alıntısı gösterilir.
5. **PDF Özeti** ile önizleme menüsündeki belgeyi özetleyebilirsin. Quiz için soru sayısını
   ayarla ve **Soru Oluştur** düğmesine bas.
   Quiz bitince **Yanlışları tekrar çöz** ile yanlış cevapları yeniden dene.

Quizde hedeflenen sayıdan az soru çıkabilir. **Son soru üretim raporu**,
hangi sayfaların denendiğini ve kaç adayın kontrolleri geçtiğini gösterir.

### Komut satırı
Önce PDF'leri `data/pdfs/` klasörüne koyup indeksle:
```powershell
python index.py
```
Ardından soru-cevap arayüzünü başlat:
```powershell
python ask.py
```

Vektör araması, `src/chunker.py` içindeki parça boyutu ve örtüşme ayarlarıyla
çalışır; Chroma veritabanı proje içindeki `data/chroma/` dizininde tutulur.

## Yapı
- `src/pdf_loader.py`: PDF'ten sayfa sayfa metin
- `src/chunker.py`: metni parçalara bölme
- `src/vector_store.py`: embedding + ChromaDB + arama
- `src/llm_client.py`: Ollama LLM bağlantısı
- `src/rag.py`: kaynağa dayalı cevap üretme
- `src/question_generator.py`: PDF cümlelerinden quiz adayı üretme ve denetleme
- `tests/`: her aşama için küçük testler
