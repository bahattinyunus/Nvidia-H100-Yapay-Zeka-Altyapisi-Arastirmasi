# Nvidia Hopper Donanım Mimarisi & H100 Derinlemesine İnceleme

Nvidia H100 (Hopper mimarisi), yapay zeka ve yüksek başarımlı hesaplama (HPC) iş yükleri için özel tasarlanmış bir mimaridir. Önceki nesil Ampere (A100) mimarisine kıyasla özellikle Büyük Dil Modellerinin (LLM) eğitim ve çıkarım süreçlerinde devrimsel yenilikler getirmiştir.

---

## 1. H100 SXM5 ve H100 PCIe Karşılaştırması

H100 GPU'ları temelde iki fiziksel form faktöründe sunulur: **SXM5** (doğrudan anakarta entegre modül) ve **PCIe Gen 5** (standart genişleme kartı). SXM5 sürümü, daha yüksek güç limiti (TDP) ve NVLink bant genişliği sayesinde büyük LLM kümelerinin inşasında birincil tercihtir.

| Özellik | Nvidia H100 SXM5 | Nvidia H100 PCIe |
| :--- | :--- | :--- |
| **Form Faktörü** | SXM5 (HGX Kartı) | PCIe Dual-Slot Kartı |
| **Güç Tüketimi (TDP)** | 700 Watt | 300 - 350 Watt (Ayarlanabilir) |
| **Bellek Tipi** | 80 GB HBM3 | 80 GB HBM3 |
| **Bellek Bant Genişliği** | ~3.35 TB/s | ~2.0 TB/s |
| **FP64 Performansı** | 34 TFLOPS | 26 TFLOPS |
| **TF32 Tensor Core** | 1,000 TFLOPS (2,000 Sparse) | 800 TFLOPS (1,600 Sparse) |
| **FP16 Tensor Core** | 1,000 TFLOPS (2,000 Sparse) | 800 TFLOPS (1,600 Sparse) |
| **FP8 Tensor Core** | 2,000 TFLOPS (4,000 Sparse) | 1,600 TFLOPS (3,200 Sparse) |
| **NVLink Bant Genişliği** | 900 GB/s (NVLink 4) | 600 GB/s (Sadece köprü ile sınırlı kartlarda) |
| **Bağlantı Arayüzü** | SXM5 Soket / HGX Anakart | PCIe Gen 5 x16 (128 GB/s çift yönlü) |

---

## 2. Nesiller Arası Karşılaştırma: A100'den Blackwell'e (GB200)

Nvidia'nın veri merkezi GPU'larının gelişim çizgisi, yapay zeka modellerinin milyarlarca parametreden trilyonlarca parametreye ölçeklenmesini sağlamıştır. Aşağıdaki tablo, A100'den güncel Blackwell nesline kadar olan temel farkları özetlemektedir:

| Donanım Nesli | GPU Model | Mimari | Bellek Kapasitesi / Tipi | Bellek Bant Genişliği | FP8 Tensor Core FLOPS (Dense) | NVLink Sürümü / Hızı |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Ampere (2020)** | A100 80GB | Ampere | 80 GB HBM2e | 2.0 TB/s | Desteklemiyor (FP16: 312 TFLOPS) | NVLink 3 / 600 GB/s |
| **Hopper (2022)** | H100 SXM5 | Hopper | 80 GB HBM3 | 3.35 TB/s | 1,979 TFLOPS | NVLink 4 / 900 GB/s |
| **Hopper+ (2024)**| H200 SXM | Hopper | 141 GB HBM3e | 4.8 TB/s | 1,979 TFLOPS | NVLink 4 / 900 GB/s |
| **Blackwell (2025)**| B200 | Blackwell | 192 GB HBM3e | 8.0 TB/s | 9,000 TFLOPS | NVLink 5 / 1.8 TB/s |
| **Blackwell Co-proc**| GB200 Superchip | Blackwell | 384 GB HBM3e (Toplam) | 16.0 TB/s (Toplam) | 20,000 TFLOPS (FP4 ile) | NVLink 5 / 1.8 TB/s |

> [!NOTE]
> **H200 Neden Önemli?** H200, hesaplama gücü (FLOPS) olarak H100 ile aynı mimariyi kullanır. Ancak bellek kapasitesinin 80GB'tan 141GB'a çıkarılması ve bellek bant genişliğinin %40 artırılması sayesinde, büyük LLM'lerin çıkarım (inference) süreçlerinde H100'e kıyasla neredeyse 2 kat performans artışı sunar.

---

## 3. Transformer Engine (FP8 Hassasiyeti)

H100 ile sunulan en kritik yeniliklerden biri **Transformer Engine (Transformer Motoru)** yazılım-donanım entegrasyonudur.

* **FP8 Nedir?** Geleneksel olarak derin öğrenme modelleri FP16 (16-bit Floating Point) veya BF16 formatlarında eğitilir. FP8, hassasiyeti 8-bite düşürerek bellek gereksinimini yarı yarıya azaltır ve işlem birimlerinin saniyede yapabileceği matris çarpımı miktarını teorik olarak ikiye katlar.
* **Dinamik Ölçekleme (Dynamic Scaling):** Transformer Engine, modelin eğitimi sırasında katmanların gradyan ve aktivasyon değerlerini sürekli analiz eder. Hassasiyet kaybını (underflow/overflow) engellemek için FP8 formatının iki varyasyonu olan **E4M3** (1-bit işaret, 4-bit üs, 3-bit mantis) ve **E5M2** (1-bit işaret, 5-bit üs, 2-bit mantis) formatları arasında dinamik olarak geçiş yapar ve ölçekleme faktörünü ayarlar.
* **Çıkarım Kolaylığı:** Eğitim FP8 ile yapıldığında veya sonradan FP8'e kuantize edildiğinde, çıkarım süreci ek dönüştürme gerektirmeden doğrudan donanım üzerinde çalışarak inanılmaz bir hız (throughput) ve düşük gecikme (latency) sunar.

---

## 4. NVLink 4 & NVSwitch Teknolojisi

Büyük dil modelleri tek bir GPU'nun bellek sınırlarına sığmaz. Bu nedenle GPU'lar arası iletişim hızı hayati öneme sahiptir.

* **900 GB/s NVLink 4:** H100 SXM5 GPU'su, 18 adet NVLink 4 hattına sahiptir. Her hat çift yönlü 50 GB/s hız sunar, bu da toplamda saniyede 900 GB'lık çift yönlü bant genişliği sağlar. Bu hız, PCIe Gen 5'in teorik hızından yaklaşık 7 kat daha fazladır.
* **NVSwitch 3:** Sunucu içinde GPU'lar arası tam örgü (full mesh) bağlantı kurmak ve düğümler (nodes) arasında ölçekleme yapmak için NVSwitch çiplerinden yararlanılır. Her NVSwitch çipi, saniyede 3.2 TB'lık anahtarlama kapasitesi sunar.
* **Sunucular Arası Ölçekleme (Scale-out):** NVLink Network teknolojisi sayesinde, birden fazla sunucu (örneğin 32 adet HGX H100 sunucusu, toplam 256 adet GPU) NVLink üzerinden doğrudan tek bir devasa GPU kümesiymiş gibi birbirleriyle yüksek hızlı iletişim kurabilir.
