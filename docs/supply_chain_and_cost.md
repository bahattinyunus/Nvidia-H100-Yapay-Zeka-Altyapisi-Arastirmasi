# Küresel Donanım Tedarik Zinciri & Toplam Sahip Olma Maliyeti (TCO) Analizi

Nvidia H100 GPU'ları, sadece saf hesaplama güçleriyle değil, aynı zamanda küresel teknoloji jeopolitiği, tedarik zinciri darboğazları ve devasa maliyet yapılarıyla da yapay zeka sektörünün merkezinde yer alır. Bu belgede H100 üretimindeki darboğazlar, toplam sahip olma maliyeti ve alternatif donanım çözümleri analiz edilmektedir.

---

## 1. H100 Üretim Süreci ve CoWoS Darboğazı

H100 çiplerinin üretim süreci, tek bir firmanın fabrikasında başlayıp biten bir süreç değildir; dünya genelinde son derece hassas ve tekel konumundaki birkaç düğüme bağımlıdır.

### A. TSMC 4N Süreci ve Silikon Üretimi
Nvidia H100 GPU'ları, Tayvan merkezli TSMC (Taiwan Semiconductor Manufacturing Company) tarafından, Hopper mimarisine özel optimize edilmiş **TSMC 4N (5nm sınıfı)** transistör üretim süreciyle üretilir. Çipin kalbi (logic die), milyarlarca transistörü barındıran devasa bir monolitik yapıdır.

### B. CoWoS (Chip-on-Wafer-on-Substrate) Paketleme Darboğazı
H100 üretimindeki asıl sınır kapasitesi, transistörlerin basılması değil, TSMC'nin tescilli gelişmiş paketleme teknolojisi olan **CoWoS** aşamasıdır:
* **Çalışma Prensibi:** H100 GPU'su, ana hesaplama çipi (logic die) ile yüksek hızlı HBM3 bellek yığınlarının (stack) çok yakın ve entegre şekilde bir araya getirilmesini gerektirir. Bu bileşenler, **silikon interposer** adı verilen son derece ince ve iletken bir katmanın üzerine yan yana dizilir (2.5D paketleme).
* **Neden Darboğaz?** CoWoS paketleme hatları kurmak, milyarlarca dolarlık yatırım ve yüksek hassasiyet gerektirir. 2023 ve 2024 yıllarında, TSMC'nin CoWoS hatlarının kapasitesi küresel yapay zeka çipi talebini karşılayamamış, bu da H100 teslimat sürelerinin 1 yıla kadar uzamasına neden olmuştur.

### C. ASML ve EUV Litografisi
TSMC fabrikalarında 4N/5nm çiplerin üretilebilmesi için Hollandalı **ASML** firmasının ürettiği **EUV (Extreme Ultraviolet - Aşırı Morötesi)** litografi makineleri zorunludur. Dünyada bu makineleri üretebilen tek firma ASML olduğundan, tüm H100 üretim hacmi dolaylı olarak ASML'in yıllık EUV üretim kapasitesine bağlıdır.

---

## 2. Toplam Sahip Olma Maliyeti (TCO) Analizi: CAPEX vs. OPEX

Yapay zeka altyapısı kuracak bir kuruluş için en kritik karar, fiziksel H100 sunucuları satın almak (CAPEX) ile bulut sağlayıcılarından (AWS, Azure, OCI vb.) kiralamak (OPEX) arasındaki maliyet dengesidir.

Aşağıda, standart **8x H100 SXM5 HGX** sunucusu için 3 yıllık bir kullanım senaryosuna göre TCO tahmini yapılmıştır.

### A. Satın Alma Senaryosu (CAPEX - Kendi Veri Merkezinizi Kurma)
* **Sunucu Satın Alma Bedeli:** ~320.000 USD (8 adet H100, 2 adet CPU, RAM ve kasa dahil).
* **Ağ Altyapısı Maliyeti:** ~30.000 USD (Mellanox NDR 400G InfiniBand kartları, kablolar ve Quantum-2 switch payı).
* **Enerji Tüketim Maliyeti (3 Yıllık):**
  - Sunucu gücü: ~10.2 kW
  - 3 yıllık toplam tüketim: \(10.2 \text{ kW} \times 24 \text{ saat} \times 365 \text{ gün} \times 3 \text{ yıl} \approx 268.056 \text{ kWh}\)
  - PUE çarpanı (1.3): \(268.056 \times 1.3 \approx 348.472 \text{ kWh}\)
  - Elektrik birim fiyatı (Ortalama ticari $0.12/kWh): ~41.800 USD.
* **Veri Merkezi Kabin Alanı & Soğutma Kiralama (Colocation - 3 Yıllık):** ~45.000 USD.
* **Bakım, İşletme ve Mühendislik Payı:** ~25.000 USD.
* **3 Yıllık Toplam CAPEX TCO:** **~461.800 USD** (GPU başına yıllık maliyet ~19.200 USD).

### B. Bulut Kiralama Senaryosu (OPEX - Rezervasyonlu Bulut Altyapısı)
* **Saatlik H100 Ücreti (3 Yıllık Taahhütlü):** GPU başına saatlik ~$2.00 USD (HGX sunucu saati ~$16.00).
* **3 Yıllık Bulut Faturası:**
  - Saat sayısı: \(24 \times 365 \times 3 = 26.280 \text{ saat}\)
  - Sunucu kiralama bedeli: \(26.280 \text{ saat} \times 16 \text{ USD/saat} \approx \mathbf{420.480 \text{ USD}}\).
* **Saatlik H100 Ücreti (Kısa Vadeli/On-Demand):** GPU başına saatlik ~$3.00 - $4.00 USD. Bu durumda maliyet **~630.000 - $840.000 USD** arasına çıkmaktadır.

> [!TIP]
> **Karar Kriteri:** Eğer GPU kullanım oranınız (utilization) %85'in üzerinde olacaksa ve uzun vadeli yatırım bütçeniz (CAPEX) varsa, kendi sunucunuzu satın almak daha karlıdır. Ancak esneklik, kurulum hızı ve operasyonel kolaylık aranıyorsa bulut kiralama (OPEX) kaçınılmazdır.

---

## 3. H100 Alternatifleri ve Rakip Çipler

Nvidia'nın yazılım ekosistemindeki tekelini (CUDA) kırmak ve donanım tedarik kısıtlarını aşmak amacıyla rakip şirketler güçlü alternatifler sunmaktadır.

```mermaid
graph TD
    A["Yapay Zeka Donanım Ekosistemi"] --> B["Nvidia (CUDA Tekeli)"]
    A --> C["Diğer Yarıiletken Üreticileri"]
    A --> D["Bulut Devleri (ASIC)"]
    
    B --> B1["H100 SXM5 / H200"]
    C --> C1["AMD Instinct MI300X (ROCm)"]
    C --> C2["Intel Gaudi 3 (OneAPI)"]
    D --> D1["Google TPU v5p (JAX/XLA)"]
    D --> D2["AWS Trainium2"]
    D --> D3["Meta MTIA"]
```

### A. AMD Instinct MI300X
* **En Büyük Avantajı:** 192 GB HBM3 belleğe sahiptir (H100'ün 80GB belleğinin iki katından fazla) ve 5.3 TB/s bellek bant genişliği sunar.
* **Kullanım Alanı:** Büyük LLM çıkarım süreçlerinde (Inference), tek bir GPU'ya daha büyük modeller sığdırılabildiği için maliyeti ciddi oranda düşürür.
* **Yazılım:** AMD'nin **ROCm** yazılım yığını PyTorch ile entegre çalışarak CUDA kod tabanlarının AMD üzerinde kolayca çalışmasını sağlar.

### B. Google TPU (Tensor Processing Unit) v5p
* **Mimari:** Google tarafından yapay zeka eğitimi için özel olarak geliştirilmiş ASIC tasarımıdır.
* **Güç:** Tek bir pod içerisinde 8.960 TPU v5p yüksek hızlı optik ağlarla bağlanabilir. Özellikle JAX ve XLA derleyicileri ile çalışan projelerde H100 kümelerine kıyasla çok yüksek fiyat/performans sağlar.

### C. Intel Gaudi 3
* **Özellikler:** Çip üzerinde entegre 24 adet 200 Gbps Ethernet portu bulundurur. Bu sayede harici ağ kartı (NIC) maliyetlerini tamamen ortadan kaldırır.
* **Fiyatlandırma:** H100'e kıyasla çok daha agresif ve uygun fiyatlarla pazara sunulmuştur.
