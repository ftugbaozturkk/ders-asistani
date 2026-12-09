import hashlib
import os
import re
import tempfile
import uuid

import streamlit as st

from src.question_generator import extract_quiz_sentences, generate_quiz_candidates
from src.facts import norm
from src.chunker import chunk_pages
from src.pdf_loader import extract_pages
from src.question_generator import generate_questions
from src.rag import answer_question
from src.summarizer import summarize_pages
from src.vector_store import build_index

st.set_page_config(
    page_title="Yapay Zekâ Öğrenci Asistanı",
    page_icon="🎓",
    layout="wide"
)

# ---------------------------------------------------------------------------
# Oturum durumu
# ---------------------------------------------------------------------------

# İlk sohbeti oluştur
if "sohbetler" not in st.session_state:
    ilk_id = str(uuid.uuid4())

    st.session_state.sohbetler = {
        ilk_id: {
            "baslik": "Yeni Sohbet",
            "mesajlar": []
        }
    }

    st.session_state.aktif_sohbet = ilk_id

# Bu oturumda işlenip indekslenen PDF'lerin kimlikleri
if "islenen_pdfler" not in st.session_state:
    st.session_state.islenen_pdfler = set()


# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------

def yeni_sohbet():
    """Yeni, boş bir sohbet oluşturup aktif yapar."""
    sohbet_id = str(uuid.uuid4())

    st.session_state.sohbetler[sohbet_id] = {
        "baslik": "Yeni Sohbet",
        "mesajlar": []
    }

    st.session_state.aktif_sohbet = sohbet_id


def pdf_kimligi(dosya):
    """PDF içeriğinden kısa ve kararlı bir kimlik üretir."""
    return hashlib.sha256(dosya.getvalue()).hexdigest()[:16]


def pdf_sayfalari(dosya):
    """Yüklenen PDF dosyasından sayfa metinlerini çıkarır."""
    kimlik = pdf_kimligi(dosya)
    cache = st.session_state.setdefault("pdf_sayfa_cache", {})
    if kimlik in cache:
        return cache[kimlik]
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as gecici:
        gecici.write(dosya.getvalue())
        yol = gecici.name
    try:
        sayfalar = extract_pages(yol)
        # Oturum belleğini sınırlı tut; yakın zamanda kullanılan 3 PDF saklanır.
        cache[kimlik] = sayfalar
        while len(cache) > 3:
            cache.pop(next(iter(cache)))
        return sayfalar
    finally:
        os.unlink(yol)


def pdfleri_isle(dosyalar):
    """PDF'leri parçalayıp vektör veritabanına kaydeder. Toplam parça sayısını döndürür."""
    toplam = 0
    for dosya in dosyalar:
        kimlik = pdf_kimligi(dosya)
        parcalar = chunk_pages(pdf_sayfalari(dosya))

        # Parça kimliklerine PDF kimliği eklenir: iki PDF birbirinin üzerine yazmaz.
        for parca in parcalar:
            parca["id"] = f"{kimlik}_{parca['id']}"

        if parcalar:
            build_index(parcalar, source_id=kimlik)
            st.session_state.islenen_pdfler.add(kimlik)
            toplam += len(parcalar)
    return toplam


def pdfler_hazir(dosyalar):
    """Yüklü PDF'lerin hepsi bu oturumda işlendi mi?"""
    return bool(dosyalar) and all(
        pdf_kimligi(d) in st.session_state.islenen_pdfler for d in dosyalar
    )


def ozet_olustur(dosya, sohbet_id):
    """PDF'in özetini çıkarıp sohbete asistan mesajı olarak ekler."""
    kimlik = pdf_kimligi(dosya)
    cache = st.session_state.setdefault("pdf_ozet_cache", {})
    ozet = cache.get(kimlik)
    if not ozet:
        durum = st.empty()
        durum.info("PDF sayfaları okunuyor...")
        ilerleme = st.progress(0, text="Özet hazırlanıyor...")
        try:
            sayfalar = pdf_sayfalari(dosya)
            ozet = summarize_pages(
                sayfalar,
                progress=lambda i, n: ilerleme.progress(
                    i / n, text=f"Özet hazırlanıyor... bölüm {i}/{n} işleniyor"
                ),
            )
        finally:
            ilerleme.empty()
            durum.empty()
        cache[kimlik] = ozet
    messages = st.session_state.sohbetler[sohbet_id]["mesajlar"]
    title = f"📝 **{dosya.name} özeti**"
    existing = next((
        message for message in messages
        if message["rol"] == "assistant" and message["icerik"].startswith(title)
    ), None)
    summary_message = {
        "rol": "assistant",
        "icerik": (
            f"{title}\n\n{ozet}\n\n"
            "*Bu özet yapay zekâ tarafından üretildi. Önemli "
            "bilgileri belirtilen sayfalardan kontrol et.*"
        ),
        "kaynaklar": [],
    }
    if existing:
        existing.update(summary_message)
    else:
        messages.append(summary_message)

def pdfden_kisa_cevapli_quiz(dosyalar, adet, rapor=None):
    sorular = []
    gorulen_sorular = set()
    kullanilan_alintilar = set()
    sayfalar = []

    tum_sayfalar = [
        (belge_no, dosya.name, sayfa)
        for belge_no, dosya in enumerate(dosyalar)
        for sayfa in pdf_sayfalari(dosya)
    ]
    uygun_sayfalar = {}
    for konum, (_, pdf_adi, sayfa) in enumerate(tum_sayfalar):
        bloklar = sayfa.get("yapi", {}).get("bloklar", [])
        metin_bloklari = []
        for blok in bloklar:
            blok_metni = blok["metin"]
            if not blok["tamami_kalin"] and blok["kalin"]:
                baslik = blok["kalin"][0]
                if baslik.istitle() and len(baslik.split()) <= 4:
                    blok_metni = blok_metni.removeprefix(baslik + " ")
            metin_bloklari.append(blok_metni)
        metin = "\n\n".join(metin_bloklari).strip()
        metin = metin or sayfa["text"].strip()
        metin = metin[:4000]
        if extract_quiz_sentences(metin):
            uygun_sayfalar[konum] = (pdf_adi, sayfa["page"], metin)

    if len(dosyalar) > 1:
        belge_konumlari = {}
        for konum in uygun_sayfalar:
            belge_no = tum_sayfalar[konum][0]
            belge_konumlari.setdefault(belge_no, []).append(konum)
        for konumlar in list(belge_konumlari.values())[:adet]:
            sayfalar.append(uygun_sayfalar.pop(konumlar[len(konumlar) // 2]))

    son = len(tum_sayfalar) - 1
    hedefler = (son // 4, son // 2, 3 * son // 4)
    for hedef in hedefler:
        if len(sayfalar) >= 3 or not uygun_sayfalar:
            break
        konum = min(uygun_sayfalar, key=lambda i: (abs(i - hedef), i))
        sayfalar.append(uygun_sayfalar.pop(konum))
    if len(dosyalar) == 1:
        sayfalar.sort(key=lambda sayfa: sayfa[1])

    def sayfadan_ekle(pdf_adi, sayfa_no, metin, limit=None, yedek_aday=0):
        onceki_sayi = len(sorular)
        eklenecek = adet - onceki_sayi
        if limit is not None:
            eklenecek = min(eklenecek, limit)
        istatistik = {"pdf_adi": pdf_adi, "sayfa": sayfa_no}
        adaylar = generate_quiz_candidates(
            metin,
            page=sayfa_no,
            count=min(5, eklenecek + yedek_aday),
            excluded_quotes=kullanilan_alintilar,
            stats=istatistik,
        )

        for aday in adaylar:
            soru_anahtari = norm(aday["soru"])
            alinti_anahtari = norm(aday["kaynak_alinti"])
            if soru_anahtari in gorulen_sorular or alinti_anahtari in kullanilan_alintilar:
                neden = (
                    "Aynı soru daha önce eklendi" if soru_anahtari in gorulen_sorular
                    else "Kaynak cümle daha önce kullanıldı"
                )
                istatistik["elenen_adaylar"].append(("Quiz seçimi", neden, aday["soru"]))
                continue

            gorulen_sorular.add(soru_anahtari)
            kullanilan_alintilar.add(alinti_anahtari)
            sorular.append({
                "soru": aday["soru"],
                "kisa_cevap": True,
                "secenekler": [aday["dogru_cevap"]],
                "dogru_index": 0,
                "aciklama": "",
                "pdf_adi": pdf_adi,
                "sayfa": aday["sayfa"],
                "kaynak_alinti": aday["kaynak_alinti"],
            })

            if len(sorular) - onceki_sayi >= eklenecek:
                break

        eklenen = len(sorular) - onceki_sayi
        if rapor is not None:
            rapor.append({**istatistik, "quize_eklenen": eklenen})
        return eklenen

    ilk_tur_sonuclari = []
    for no, (pdf_adi, sayfa_no, metin) in enumerate(sayfalar):
        limit = None
        if len(dosyalar) > 1:
            limit = max(1, (adet - len(sorular)) // (len(sayfalar) - no))
        eklenen = sayfadan_ekle(pdf_adi, sayfa_no, metin, limit)
        ilk_tur_sonuclari.append((eklenen, pdf_adi, sayfa_no, metin))
        if len(sorular) >= adet:
            return sorular

    ek_sayfa_denendi = False
    # Try up to two fresh pages when the initial pages leave a shortfall.
    for _ in range(2):
        yeni_cumle_sayilari = {
            konum: len({
                norm(cumle) for cumle in extract_quiz_sentences(metin)
            } - kullanilan_alintilar)
            for konum, (_, _, metin) in uygun_sayfalar.items()
        }
        en_iyi_konum = max(yeni_cumle_sayilari, key=yeni_cumle_sayilari.get, default=None)
        if en_iyi_konum is None or not yeni_cumle_sayilari[en_iyi_konum]:
            break
        sayfadan_ekle(*uygun_sayfalar.pop(en_iyi_konum), yedek_aday=2)
        ek_sayfa_denendi = True
        if len(sorular) >= adet:
            return sorular
    if ek_sayfa_denendi:
        return sorular

    tekrar_sayisi = 0
    for eklenen, pdf_adi, sayfa_no, metin in sorted(ilk_tur_sonuclari, key=lambda sonuc: sonuc[0]):
        yeni_cumleler = {norm(cumle) for cumle in extract_quiz_sentences(metin)} - kullanilan_alintilar
        if not yeni_cumleler:
            continue
        sayfadan_ekle(pdf_adi, sayfa_no, metin, yedek_aday=2)
        tekrar_sayisi += 1
        if len(sorular) >= adet or tekrar_sayisi == 2:
            break

    return sorular

def sorulari_uret(dosya, adet):
    """Özetteki bilgilerden, daha önce sorulmayan quiz üretir."""
    sayfalar = pdf_sayfalari(dosya)
    kimlik = pdf_kimligi(dosya)
    ozet_cache = st.session_state.setdefault("pdf_ozet_cache", {})
    ozet = ozet_cache.get(kimlik)
    if not ozet:
        raise ValueError("Önce 'PDF Özeti' düğmesiyle özeti oluşturup görüntüle.")

    history = st.session_state.setdefault("quiz_soru_gecmis", {})
    asked_questions = history.setdefault(kimlik, [])
    ilerleme = st.progress(
        0, text="Sorular hazırlanıyor... (birkaç dakika sürebilir)"
    )
    istatistik = {}
    try:
        sorular = generate_questions(
            sayfalar,
            stats=istatistik,
            n=adet,
            summary_text=ozet,
            exclude_questions=asked_questions,
            progress=lambda i, n: ilerleme.progress(
                i / n, text=f"Sorular hazırlanıyor... {i}/{n}"
            ),
        )
    finally:
        ilerleme.empty()
    if not sorular:
     st.write(istatistik)
    if sorular:
        history[kimlik] = list(dict.fromkeys(
            asked_questions + [s["soru"] for s in sorular]
        ))[-300:]
    return sorular


# ---------------------------------------------------------------------------
# Quiz
# ---------------------------------------------------------------------------

def quiz_temizle():
    """Quiz'i ve seçilen şıkları sıfırlar."""
    for anahtar in [k for k in st.session_state.keys() if k.startswith("quiz_secim_")]:
        del st.session_state[anahtar]
    st.session_state.pop("quiz", None)
    st.session_state.pop("quiz_ozet_oncesi", None)

KISA_CEVAP_ALTERNATIFLERI = {
    "gri seviyeli bir görüntünün histogramı": ("histogram",),
}


def _quiz_cevap_dogru(soru, cevap):
    beklenen = soru["secenekler"][soru["dogru_index"]]
    if not soru.get("kisa_cevap"):
      return cevap == beklenen
    def karsilastirma_metni(metin):
        metin = " ".join(norm(metin).split())
        metin = re.sub(r"""^[ .,!?:;…“”"']+""",
                       lambda m: m[0][-1] if m[0][-1] in ".," and metin[m.end():m.end() + 1].isdigit() else "",
                       metin)
        metin = metin.rstrip(""" .,!?:;…“”"'""")
        if metin.endswith(" değişmez"):
            metin = metin.removesuffix(" değişmez") + " aynı kalır"
        return metin

    cevap_metni = karsilastirma_metni(cevap)
    beklenen_metin = karsilastirma_metni(beklenen)
    if cevap_metni == beklenen_metin:
        return True

    for tam_ad, kisa_adlar in KISA_CEVAP_ALTERNATIFLERI.items():
        if beklenen_metin == karsilastirma_metni(tam_ad):
            return any(
                cevap_metni == karsilastirma_metni(kisa_ad)
                for kisa_ad in kisa_adlar
            )

    return False

def _quiz_kaydet(i):
    """Bir şık seçilince cevabı kaydeder (soru kilitlenir)."""
    cevap = st.session_state.get(f"quiz_secim_{i}")
    if cevap and cevap.strip():
        st.session_state.quiz["cevaplar"][i] = cevap

def quiz_goster():
    quiz = st.session_state.quiz
    sorular = quiz["sorular"]
    cevaplar = quiz["cevaplar"]

    if st.button("⬅️ Sohbete dön"):
        quiz_temizle()
        st.rerun()

    st.header(f"📝 Quiz: {quiz['pdf_adi']}")
    st.caption("Sorular yapay zekâ ile PDF metninden üretildi. Cevapları kaynak sayfasından kontrol edebilirsin.")
    istenen = quiz.get("istenen", len(sorular))
    if len(sorular) < istenen:
        st.info(
            f"İstenen {istenen} sorudan {len(sorular)} soru hazır. "
            "Yalnızca kontrolleri geçen sorular quize eklendi."
        )

    dogru = sum(
        1
        for i, secim in cevaplar.items()
         if _quiz_cevap_dogru(sorular[i], secim)    )
    st.progress(
        len(cevaplar) / len(sorular),
        text=f"{len(cevaplar)}/{len(sorular)} cevaplandı · {dogru} doğru",
    )
    if len(cevaplar) == len(sorular):
        st.success(f"🎉 Quiz bitti! Sonuç: {dogru} / {len(sorular)}")

        yanlis_sorular = [
            soru
            for i, soru in enumerate(sorular)
            if not _quiz_cevap_dogru(soru, cevaplar[i])
        ]

        if yanlis_sorular and st.button("Yanlışları tekrar çöz"):
            for i in range(len(sorular)):
                st.session_state.pop(f"quiz_secim_{i}", None)

            quiz["sorular"] = yanlis_sorular
            quiz["cevaplar"] = {}
            quiz["istenen"] = len(yanlis_sorular)
            st.rerun()

    for i, s in enumerate(sorular):
        with st.container(border=True):
            soru_metni = re.sub(r"^\s*\d+\)\s*", "", s["soru"], count=1)
            st.markdown(f"**{soru_metni}**")
            kaynak_pdf = s.get("pdf_adi", quiz["pdf_adi"])
            st.caption(f"PDF: {kaynak_pdf}")
            if s.get("kisa_cevap"):
                with st.form(f"quiz_form_{i}"):
                    st.text_input(
                        "Kısa cevabın",
                        key=f"quiz_secim_{i}",
                        disabled=i in cevaplar,
                    )
                    st.form_submit_button(
                        "Cevabı gönder",
                        on_click=_quiz_kaydet,
                        args=(i,),
                        disabled=i in cevaplar,
                    )
            else:
                st.radio(
                    "Cevabın",
                    s["secenekler"],
                    index=None,
                    key=f"quiz_secim_{i}",
                    disabled=i in cevaplar,
                    on_change=_quiz_kaydet,
                    args=(i,),
                    label_visibility="collapsed",
                )
            if i in cevaplar:
                dogru_secenek = s["secenekler"][s["dogru_index"]]
                if _quiz_cevap_dogru(s, cevaplar[i]):
                    st.success("✅ Doğru!")
                else:
                    st.error(
                        f"❌ Yanlış. Senin cevabın: {cevaplar[i]}  \n"
                        f"Doğru cevap: **{dogru_secenek}**"
                    )
                if s["aciklama"]:
                    st.write("💡 " + s["aciklama"])
                st.text(f"{kaynak_pdf} | Sayfa {s['sayfa']}: {s['kaynak_alinti']}")


# ---------------------------------------------------------------------------
# Sol panel
# ---------------------------------------------------------------------------

with st.sidebar:

    st.title("🎓 Öğrenci Paneli")

    if st.button("➕ Yeni Sohbet", use_container_width=True):
        yeni_sohbet()
        st.rerun()

    st.divider()

    st.subheader("💬 Sohbetlerim")

    for sohbet_id in reversed(list(st.session_state.sohbetler.keys())):

        sohbet = st.session_state.sohbetler[sohbet_id]

        if st.button(
            "💬 " + sohbet["baslik"],
            key="sohbet_" + sohbet_id,
            use_container_width=True
        ):
            st.session_state.aktif_sohbet = sohbet_id
            st.rerun()

    st.divider()

    # PDF yükleme
    st.subheader("📄 PDF Dosyalarım")

    aktif_id = st.session_state.aktif_sohbet

    dosyalar = st.file_uploader(
        "Ders notlarını buraya yükle",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_" + aktif_id
    )

    if dosyalar:
        st.success(f"{len(dosyalar)} PDF yüklendi!")

        for dosya in dosyalar:
            st.write("📄 " + dosya.name)

        if st.button("📚 PDF'leri İşle", key="pdf_isle"):
            try:
                with st.spinner("PDF dosyaları işleniyor..."):
                    toplam_parca = pdfleri_isle(dosyalar)

                st.success(
                    f"PDF'ler işlendi! "
                    f"{toplam_parca} metin parçası hazır."
                )

            except Exception as hata:
                st.error(f"PDF işleme hatası: {hata}")

        secilen_pdf = st.selectbox(
            "Önizlenecek PDF:",
            range(len(dosyalar)),
            format_func=lambda i: dosyalar[i].name
        )

        if st.checkbox("📖 PDF Önizleme"):
            import pymupdf

            with pymupdf.open(
                stream=dosyalar[secilen_pdf].getvalue(), filetype="pdf"
            ) as belge:
                toplam = len(belge)
                sayfa_no = st.number_input(
                    "Sayfa",
                    min_value=1,
                    max_value=toplam,
                    value=1,
                    step=1,
                    key=f"onizleme_sayfa_{secilen_pdf}",
                )
                resim = belge[sayfa_no - 1].get_pixmap(dpi=110).tobytes("png")

            st.image(resim, caption=f"Sayfa {sayfa_no} / {toplam}")

    else:
        st.info("Henüz PDF yüklenmedi.")

    st.divider()

    # Çalışma araçları
    st.subheader("🧠 Çalışma Araçları")

    if st.button("📝 PDF Özeti", use_container_width=True):
        if not dosyalar:
            st.warning("Önce bir PDF yükle.")
        else:
            try:
                # Quiz ekranda kalırsa sohbet mesajı gizli olur. Özeti gösterirken
                # quiz'i sakla; kullanıcı tek tıkla aynı quiz'e dönebilir.
                if st.session_state.get("quiz"):
                    st.session_state.quiz_ozet_oncesi = st.session_state.pop("quiz")
                ozet_olustur(dosyalar[secilen_pdf], aktif_id)
            except Exception as hata:
                st.error(f"Özet hatası: {hata}")
            else:
                st.rerun()

    pdfler_by_id = {pdf_kimligi(dosya): dosya for dosya in dosyalar}
    secili_pdf_kimlikleri = list(pdfler_by_id)
    if len(pdfler_by_id) > 1:
        secili_pdf_kimlikleri = st.multiselect(
            "Sohbet ve quiz için PDF seç",
            options=list(pdfler_by_id),
            default=list(pdfler_by_id),
            format_func=lambda kimlik: pdfler_by_id[kimlik].name,
            placeholder="PDF’i seçiniz",
            key="calisma_pdf_secimi_" + aktif_id,
        )
    secili_pdfler = [pdfler_by_id[kimlik] for kimlik in secili_pdf_kimlikleri]

    soru_sayisi = st.slider("Soru sayısı", 5, 15, 5)

    if st.button("✅ Soru Oluştur", use_container_width=True):
        if not dosyalar:
            st.warning("Önce bir PDF yükle.")
        elif not secili_pdfler:
            st.warning("Soru oluşturmak için en az bir PDF seç.")
        else:
            try:
                rapor = []
                st.session_state["son_quiz_raporu"] = rapor
                sorular = pdfden_kisa_cevapli_quiz(secili_pdfler, soru_sayisi, rapor)
            except Exception as hata:
                st.error(f"Soru üretme hatası: {hata}")
            else:
                if not sorular:
                    st.warning(
                        "Bu PDF metninden kontrolleri geçen soru bulunamadı. "
                        "Ayrıntılar için son soru üretim raporuna bak."
                    )
                else:
                    quiz_temizle()
                    st.session_state.quiz = {
                        "pdf_adi": secili_pdfler[0].name if len(secili_pdfler) == 1 else f"{len(secili_pdfler)} PDF",
                        "sorular": sorular,
                        "cevaplar": {},
                        "istenen": soru_sayisi,
                    }
                    st.rerun()


    if st.session_state.get("son_quiz_raporu"):
        with st.expander("Son soru üretim raporu"):
            for no, satir in enumerate(st.session_state["son_quiz_raporu"], start=1):
                st.markdown(f"**Deneme {no} / Sayfa {satir['sayfa']}**")
                if satir.get("pdf_adi"):
                    st.text(satir["pdf_adi"])
                st.write(
                    f"Aday cümle: {satir['cumle']} | Modelden gelen: {satir['gelen']} | "
                    f"Biçim kontrolünü geçen: {satir['yapiyi_gecen']} | "
                    f"Kalite kontrolünü geçen: {satir['kabul']} | "
                    f"Quize eklenen: {satir['quize_eklenen']}"
                )
                if satir.get("kullanilmis_cumle"):
                    st.text(f"Daha önce kullanılan kaynak cümle: {satir['kullanilmis_cumle']}")
                if "uygun_bosluk" in satir:
                    st.text(f"Ön kontrolden geçen boşluk: {satir['uygun_bosluk']}")
                if "modele_sunulan_bosluk" in satir:
                    st.text(f"Modele sunulan boşluk: {satir['modele_sunulan_bosluk']}")
                for asama, neden, aday in satir.get("elenen_adaylar", []):
                    st.text(f"{asama} · {neden}" + (f" — {aday}" if aday else ""))
                for soru in satir.get("kalite_elenen", []):
                    st.text(f"Kalite kontrolünden geçmedi: {soru}")


# ---------------------------------------------------------------------------
# Ana sohbet ekranı
# ---------------------------------------------------------------------------

aktif_id = st.session_state.aktif_sohbet

aktif_sohbet = st.session_state.sohbetler[aktif_id]

st.title("🎓 Yapay Zekâ Öğrenci Asistanı")

st.caption(
    "PDF dosyalarını yükle, sorularını sor, derslerine hazırlan!"
)

if pdfler_hazir(dosyalar):
    st.success(
        f"📚 {len(dosyalar)} PDF seçili. Sorularını sorabilirsin."
    )
elif dosyalar:
    st.warning(
        "PDF'ler henüz işlenmedi. Sorulardan önce sol panelden "
        "'📚 PDF'leri İşle' düğmesine bas."
    )
else:
    st.info("📄 Başlamak için sol panelden PDF yükleyebilirsin.")

st.divider()

# Quiz açıksa sohbet yerine quiz'i göster
if st.session_state.get("quiz"):
    quiz_goster()
    st.stop()

if st.session_state.get("quiz_ozet_oncesi"):
    if st.button("📝 Özeti gördüm — quiz'e geri dön"):
        st.session_state.quiz = st.session_state.pop("quiz_ozet_oncesi")
        st.rerun()

# Sohbet mesajlarını göster
for mesaj in aktif_sohbet["mesajlar"]:

    with st.chat_message(mesaj["rol"]):
        st.write(mesaj["icerik"])

        if mesaj.get("kaynaklar"):
            with st.expander("📌 Dayandığı kaynaklar"):
                for k in mesaj["kaynaklar"]:
                    if k.get("pdf_adi"):
                        st.text(k["pdf_adi"])
                    st.markdown(
                        f"**Sayfa {k['page']}** "
                        f"(uzaklık {k['distance']:.3f})"
                    )
                    st.text(k["text"][:300])


# Mesaj yazma alanı
soru = st.chat_input("PDF hakkında bir soru sor...")

if soru:

    # İlk sorudan sohbet başlığı oluştur
    if not aktif_sohbet["mesajlar"]:
        aktif_sohbet["baslik"] = (
            soru[:30] + "..."
            if len(soru) > 30
            else soru
        )

    aktif_sohbet["mesajlar"].append({
        "rol": "user",
        "icerik": soru
    })

    # Gerçek RAG sistemiyle cevap oluştur
    kaynaklar = []

    if not dosyalar:
        cevap = "Önce bir PDF yüklemelisin."

    elif not secili_pdfler:
        cevap = "Soru sormak için en az bir PDF seç."

    elif not pdfler_hazir(secili_pdfler):
        cevap = "Önce sol panelden '📚 PDF'leri İşle' düğmesine basmalısın."

    else:
        try:
            with st.spinner("Yapay zekâ cevap hazırlıyor..."):
                onceki_soru = next(
                    (mesaj["icerik"] for mesaj in reversed(aktif_sohbet["mesajlar"][:-1])
                     if mesaj["rol"] == "user"),
                    None,
                )
                onceki_yanit = next(
                    (
                        mesaj for mesaj in reversed(aktif_sohbet["mesajlar"][:-1])
                        if mesaj.get("rol") == "assistant"
                        and mesaj.get("kaynaklar")
                        and not mesaj.get("icerik", "").startswith("Türkçe yanıt oluşturamadım")
                    ),
                    None,
                )
                sonuc = answer_question(
                    soru,
                    source_ids=secili_pdf_kimlikleri,
                    previous_question=onceki_soru,
                    previous_answer=onceki_yanit["icerik"][:500] if onceki_yanit else None,
                )
                cevap = sonuc["answer"]
                if sonuc["found"]:
                    kaynaklar = [
                        {**kaynak, "pdf_adi": pdfler_by_id[kaynak["source_id"]].name}
                        if kaynak.get("source_id") in pdfler_by_id else kaynak
                        for kaynak in sonuc["sources"]
                    ]

        except Exception as hata:
            cevap = f"Yapay zekâ hatası: {hata}"

    aktif_sohbet["mesajlar"].append({
        "rol": "assistant",
        "icerik": cevap,
        "kaynaklar": kaynaklar
    })

    st.rerun() 
