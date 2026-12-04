# İstanbul Hava Kalitesi

Bu projede İstanbul'daki hava kirliliğinin semtten semte ve zaman içinde nasıl değiştiğini inceledim. İBB'nin açık verisinden 10 ölçüm istasyonunun 2020'den bu yana saatlik ölçümlerini topladım, temizledim ve hava durumu verisiyle birleştirdim. Ardından aşağıdaki sorulara istatistiksel yöntemlerle cevap aradım ve sonuçları interaktif bir Streamlit dashboard'unda topladım.

Proje fikri, veri analizi portföylerinde gördüğüm hava kalitesi ve halk sağlığı çalışmalarından esinlendi. Veri, sorular ve analizlerin tamamı İstanbul'a özgü.

## Araştırma soruları

1. **Hangi semtlerde hava daha kirli?** İstasyonları ortalama kirliliğe ve Dünya Sağlık Örgütü (DSÖ) sınırının aşıldığı gün sayısına göre karşılaştırdım.
2. **Kirlilik zamanla nasıl değişiyor?** Gün içi (trafik saatleri), hafta içi ve hafta sonu, aylar ve yıllar.
3. **Hava durumu ne kadar etkili?** Rüzgâr, yağmur, sıcaklık ve sınır tabaka yüksekliği (kirleticilerin karışabildiği hava katmanının kalınlığı).
4. **Pandemi kapanmalarında hava gerçekten temizlendi mi?** Ve bunun ne kadarı trafiğin azalmasından, ne kadarı o günlerin havasından kaynaklanıyordu?
5. **Yarının kirliliği tahmin edilebilir mi?** Ve basit tahminlerden ne kadar iyi?

## Bulgular

Sonuçlar 1 Ocak 2020 – 4 Aralık 2026 arasındaki verilere dayanıyor.

**Semtler arasında büyük fark var, özellikle NO₂'de.**
- Aksaray'da ortalama NO₂ 77 µg/m³. Bu değer Karadeniz kıyısındaki Kumköy'ün (16 µg/m³) neredeyse 5 katı.
- Aksaray'da günlerin %96'sında NO₂, DSÖ'nün günlük önerisi olan 25 µg/m³'ün üstünde. Şehir genelinde bu oran %75.
- PM10'da en yüksek ortalamalar Aksaray (41) ve Kartal'da (40). Şehir geneli ortalama 32 µg/m³, günlerin %16'sında DSÖ sınırı aşılıyor.

**Pazar günleri hava belirgin şekilde temiz.** NO₂ pazar günleri haftanın ortalamasından %11 düşük. Bu, NO₂'nin trafikle ne kadar yakından ilişkili olduğunu gösteriyor. Mevsim olarak NO₂ en yüksek kışın ve baharın başında (Mart'ta 46), en düşük yazın (Ağustos'ta 27).

**Hava durumu çok etkili.** Hava durumu, mevsim ve haftanın günü aynı modelde birlikte incelendiğinde:
- Sınır tabaka yüksekliği iki katına çıktığında PM10 %27, NO₂ %17 azalıyor. Kış gecelerinde bu katman alçalınca kirlilik yere yakın birikiyor.
- Rüzgâr hızındaki her 1 km/s artış NO₂'yi yaklaşık %3 azaltıyor.
- Hava durumunun etkisi çıkarıldığında kirlilik yıldan yıla azalıyor: NO₂'de yılda yaklaşık %5, PM10'da %4.

**2020 kısıtlamalarında NO₂ gerçekten düştü.** Mart–Mayıs 2020'de NO₂, o günlerin havasına göre beklenenden **%26 daha düşüktü** (%95 aralık: −%42 ile −%4). Plasebo yıllarında aynı hesap −%8 ile +%3 arasında çıktı, yani bu düşüş tesadüf gibi görünmüyor.

2021'deki 18 günlük tam kapanma için tahmin −%18. Ama dönem kısa olduğu için aralık çok geniş (−%55 ile +%47), net bir şey söylemek zor. PM10'da da sonuçlar belirsiz. PM10'a toz taşınımı, inşaat ve ısınma gibi trafik dışı kaynaklar da karıştığı için bu beklenen bir durum.

**Yarının PM10'u kısmen tahmin edilebiliyor.** 2025–2026 test döneminde:

| Model | Ortalama hata (µg/m³) | DSÖ aşımını önceden yakalama |
|---|---|---|
| Yarın bugünle aynı olur | 7.5 | %45 |
| O ayın ortalaması kadar olur | 11.1 | %0 |
| Ridge regresyon | 6.8 | %67 |
| Gradient boosting | **6.1** | **%72** |

Gradient boosting, "yarın bugünle aynı" tahminine göre hatayı %19 azaltıyor. DSÖ sınırının aşılacağı günlerin de %72'sini önceden yakalıyor. Model en çok bugünkü PM10 değerine ve yarının sınır tabaka yüksekliğine bakıyor.

![Pandemi analizi](docs/pandemi.jpg)

## Veri

- **Hava kalitesi:** [İBB Açık Veri Portalı](https://data.ibb.gov.tr) hava kalitesi servisi, İBB Açık Veri Lisansı. Saatlik PM10, NO₂, SO₂, O₃ ve CO ölçümleri.
- **Hava durumu:** [Open-Meteo](https://open-meteo.com) ERA5 arşivi, CC BY 4.0. Şehir merkezinden tek bir nokta için saatlik sıcaklık, nem, yağış, rüzgâr, basınç ve sınır tabaka yüksekliği.

İstanbul'da 28 istasyon var. Hepsine kısaca baktıktan sonra, 2020'den beri PM10 ve NO₂ ölçümleri en eksiksiz olan ve şehrin farklı tipteki bölgelerini temsil eden 10 tanesini seçtim:

| Yaka | İstasyon | Bölge tipi |
|---|---|---|
| Avrupa | Aksaray (Fatih) | Tarihi yarımada, yoğun trafik |
| Avrupa | Beşiktaş | Merkez, iş bölgesi |
| Avrupa | Bağcılar | Yoğun konut ve sanayi |
| Avrupa | Alibeyköy (Kağıthane) | Otoyol çevresi |
| Avrupa | Avcılar | Batı yakası, E-5 hattı |
| Avrupa | Arnavutköy | Şehir dışı, kuzey |
| Avrupa | Kumköy (Sarıyer) | Karadeniz kıyısı |
| Anadolu | Kadıköy | Merkez, konut |
| Anadolu | Ümraniye | Konut bölgesi |
| Anadolu | Kartal | Doğu yakası |

Bazı istasyonlarda NO₂ hiç ölçülmüyordu (Büyükada, Sultangazi gibi), bu yüzden onları seçmedim.

Bir eksik var: Open-Meteo'da 2024'ün ilk altı ayı için sınır tabaka yüksekliği verisi yok. Hava durumu modelleri ve tahmin bu günleri dışarıda bırakıyor.

![İstasyonlar](docs/harita.jpg)

## Yöntem

**Temizleme.** Sensör verileri oldukça eksik ve gürültülü olabiliyor. Bu yüzden şu kuralları uyguladım:
- Negatif ya da fiziksel olarak imkânsız değerleri çıkardım.
- 6 saat boyunca hiç değişmeyen ölçümleri de çıkardım. Bu genelde sensörün takılı kaldığı anlamına geliyor.
- Günlük ortalamayı sadece 24 saatin en az 18'i geçerliyse hesapladım. Bu, AB hava kalitesi raporlarında kullanılan %75 kuralı.
- Şehir geneli değer için o gün ölçüm yapan istasyonların medyanını aldım. Böylece tek bir bozuk sensör sonucu çekip götürmüyor.

**Hava durumunun etkisi.** Değişkenler birbirine bağlı: kışın hem sıcaklık hem sınır tabaka düşük. Bu yüzden etkileri tek tek değil, aynı regresyon modelinde birlikte inceledim. Model log(kirlilik) değerini hava durumu, ay ve haftanın günüyle açıklıyor. Günlük veriler birbirine bağımlı olduğu için standart hataları Newey–West yöntemiyle düzelttim. Bunu yapmasaydım güven aralıkları olduğundan dar çıkardı.

**Pandemi kapanmaları.** Kapanma günlerini önceki yıllarla doğrudan kıyaslamak yanıltıcı olabilir. O günler rüzgârlı geçtiyse düşüşün bir kısmı havadan gelir. Bunu ayırmak için şöyle ilerledim:
1. Pandemi sonrası "normal" yıllarda (2022 ve sonrası) hava durumu ve takvimden kirliliği tahmin eden bir model kurdum.
2. Bu modelle kapanma günlerinin, o günlerin gerçek havası ve takvimiyle **normal şartlarda** ne olacağını tahmin ettim.
3. Gerçek ölçümlerle bu tahmini karşılaştırdım.

Yöntemin güvenilir olup olmadığını görmek için bir **plasebo kontrolü** de yaptım. Aynı takvim aralığını normal yıllarda da denedim. Orada gerçek bir kapanma olmadığı için etkinin sıfıra yakın çıkması gerekiyor.

İlk denediğim güven aralığı fazla dardı. Yapay veriyle test ederken, ortada hiç etki yokken bile "etki var" diyebildiğini fark ettim. Plasebo yıllarındaki dalgalanmayı da aralığa katınca bu sorun düzeldi.

**Tahmin.** Yarının şehir geneli PM10 değerini tahmin eden iki model kurdum: Ridge regresyon ve gradient boosting. Bunları iki basit yöntemle kıyasladım: "yarın bugünle aynı olur" ve "o ayın ortalaması kadar olur". Modelleri 2020–2024 verisiyle eğittim, hiç görmedikleri 2025–2026 verisinde test ettim. Veriyi rastgele bölseydim, birbirine çok benzeyen komşu günler hem eğitimde hem testte olacak ve model olduğundan iyi görünecekti.

Yarının hava durumu olarak gerçekleşen değerleri kullandım, yani kusursuz bir hava tahmini varsaydım. Bu yüzden gerçek hayattaki hata biraz daha yüksek olur.

## Kurulum ve çalıştırma

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Temizlenmiş ve günlüğe çevrilmiş veriler (`data/*.parquet`) repoda yer aldığı için dashboard ek bir adım gerekmeden açılıyor. Veriyi sıfırdan indirip yeniden oluşturmak için:

```bash
python -m hava collect --start 2020-01-01   # ham saatlik veri -> data/raw.db (10 istasyon, ~10 dakika)
python -m hava build                        # temizleme ve günlük özetler -> data/*.parquet
pytest                                      # testler
```

İndirme sırasında istekler arasında beklenerek İBB'nin sunucusuna gereksiz yük bindirilmiyor.

## Proje yapısı

```
hava/
├── sources.py    # İBB ve Open-Meteo istemcileri
├── storage.py    # ham veri için SQLite
├── cleaning.py   # kalite kontrolü ve günlük ortalamalar
├── build.py      # ham veri -> parquet özetleri
├── analysis.py   # sıralamalar, döngüler, hava durumu modeli, kapanma analizi
├── forecast.py   # yarın için PM10 tahmini ve değerlendirme
└── __main__.py   # komut satırı
streamlit_app.py  # dashboard
tests/            # testler (yapay veriyle, cevabı bilinen durumlar)
```

Testlerin bir kısmı, cevabını önceden bildiğim yapay veriler kullanıyor. Örneğin veriye %30'luk bir "kapanma düşüşü" koyup analizin bunu bulup bulmadığına bakıyor. Etki olmayan verilerde de yanlışlıkla etki bulmadığını kontrol ediyor.

## Öğrendiklerim

- Gerçek sensör verisinin ne kadar eksik ve gürültülü olabileceğini. İstasyon seçmek bile ayrı bir analiz gerektirdi.
- İki şeyin birlikte değişmesinin, birinin diğerine sebep olduğu anlamına gelmediğini. Kapanma analizinde hava durumunun etkisini ayırmak bu yüzden gerekliydi.
- Zaman serisi verisinde güven aralığı ve model değerlendirmesi yaparken, günlerin birbirinden bağımsız olmadığını hesaba katmayı.
- Bir modelin iyi olup olmadığını anlamak için önce basit bir referansla kıyaslamayı.

## Sonraki adımlar

- Hava durumu için gerçek tahmin verisi kullanarak daha gerçekçi bir tahmin değerlendirmesi.
- Rüzgâr yönüne göre analiz (kirlilik hangi yönden geliyor?).
- Verinin her gün otomatik güncellenmesi.

**Teknolojiler:** Python, Pandas, NumPy, SciPy, statsmodels, scikit-learn, Plotly, Streamlit, SQLite, pytest
