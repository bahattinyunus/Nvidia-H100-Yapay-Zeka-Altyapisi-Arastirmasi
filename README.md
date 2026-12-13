# Nvidia H100 Yapay Zeka Altyapısı Araştırması

Bu depo, modern Büyük Dil Modellerinin (LLM) Nvidia H100 Tensor Core GPU ihtiyaçlarını, bu modellerin eğitim/çıkarım süreçlerini, küresel H100 tedarik zincirini, gelişmiş yazılım optimizasyonlarını ve veri merkezi altyapı gereksinimlerini analiz etmek amacıyla oluşturulmuş kapsamlı bir araştırma kütüphanesidir.

---

## 📌 İçindekiler
- [📊 LLM Altyapı Tahmin Aracı (h100_estimator.py)](#-llm-altyapı-tahmin-aracı-h100_estimatorpy)
- [📖 Derinlemesine İnceleme Belgeleri](#-derinlemesine-inceleme-belgeleri)
- [🤖 Modeller ve H100 Kullanımları](#-modeller-ve-h100-kullanımları)
- [⚙️ Modeller H100'ü Ne Surette Kullanıyor?](#-modeller-h100ü-ne-surette-kullanıyor)
- [🏢 H100 Sağlayıcıları ve Sağlama Yöntemleri](#-h100-sağlayıcıları-ve-sağlama-yöntemleri)
- [🚀 Donanım Özellikleri: Neden H100?](#-donanım-özellikleri-neden-h100)
- [🌐 Küresel Tedarik Zinciri ve Darboğazlar](#-küresel-tedarik-zinciri-ve-darboğazlar)
- [💰 Altyapı Maliyet Yapısı (TCO Analizi)](#-altyapı-maliyet-yapısı-tco-analizi)
- [🧬 Gelişmiş Yazılım Çekirdekleri ve Triton](#-gelişmiş-yazılım-çekirdekleri-ve-triton)
- [🛠️ Katkıda Bulunma](#-katkıda-bulunma)

---

## 📊 LLM Altyapı Tahmin Aracı (`h100_estimator.py`)

Depomuzda, LLM eğitim (training) ve çıkarım (inference) süreçlerinin H100 donanım ihtiyaçlarını, süresini, altyapı maliyetini ve enerji tüketimini hesaplayabilen etkileşimli bir Python aracı bulunmaktadır.

### Özellikler
* **Eğitim Tahmincisi:** Model boyutu (parametre) ve veri kümesi hacmine (token) göre toplam FLOP ihtiyacını hesaplar, MFU verimliliği ve GPU küme büyüklüğüne göre eğitim gün/ay süresini, veri merkezi PUE oranına göre güç tüketimini ve karbon ayak izini çıkarır.
* **Çıkarım (Inference) Tahmincisi:** Batch size ve context uzunluğuna göre gereken KV-Cache boyutunu, model ağırlık belleğini ve toplam GPU ihtiyacını hesaplar. Model şablonları (Llama 3 8B, 70B, 405B, Mistral 7B) içerir.

### Çalıştırma Yöntemleri

#### 1. İnteraktif Mod (Adım Adım Girdiler)
Herhangi bir argüman vermeden çalıştırdığınızda size seçenekleri ve soruları sorar:
```bash
python h100_estimator.py
```

#### 2. Eğitim Modu (CLI)
```bash
# 70B parametreli bir modeli, 15T token ile 1024 adet H100 GPU üzerinde eğitme tahmini:
python h100_estimator.py train -p 70 -t 15 -g 1024
```

#### 3. Çıkarım Modu (CLI)
```bash
# Llama 3 70B şablonu kullanarak, FP8 hassasiyetinde, 32 batch size ve 8192 context boyutu tahmini:
python h100_estimator.py infer --preset llama3-70b --precision FP8 -b 32 -c 8192
```

---

## 📖 Derinlemesine İnceleme Belgeleri

Araştırmanın farklı teknik boyutları için özel hazırladığımız derinlemesine belgelere göz atabilirsiniz:

1. **[Hopper Mimari ve Donanım Analizi](file:///G:/Diğer bilgisayarlar/Dizüstü Bilgisayarım/github repolarım/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi/docs/hardware_deep_dive.md)**
   * SXM5 vs. PCIe performans ve TDP (350W vs 700W) farkları.
   * H100, H200 (141GB HBM3e) ve Blackwell (B100/B200/GB200) nesiller arası karşılaştırma tabloları.
   * Transformer Engine (FP8 E4M3 ve E5M2 dinamik ölçekleme) ve NVLink 4 / NVSwitch topolojileri.
2. **[LLM Paralelleştirme ve Yazılım Optimizasyonları](file:///G:/Diğer bilgisayarlar/Dizüstü Bilgisayarım/github repolarım/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi/docs/training_inference_parallelism.md)**
   * Tensor (TP), Pipeline (PP), Veri (DP) ve FSDP/ZeRO paralelleştirme tekniklerinin farkları.
   * HGX H100 8-GPU sunucu topolojileri ve NVLink örüntüsü.
   * vLLM (PagedAttention) ve TensorRT-LLM (In-Flight Batching) motoru optimizasyonları.
3. **[Veri Merkezi Soğutma, Enerji ve Ağ Altyapısı](file:///G:/Diğer bilgisayarlar/Dizüstü Bilgisayarım/github repolarım/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi/docs/networking_cooling_datacenter.md)**
   * InfiniBand NDR (400Gbps) vs. RoCEv2 (RDMA over Converged Ethernet) ve Quantum-2 switch mimarisi.
   * Sıvı Soğutma (Direct-to-Chip, RDHx) ve güç yoğunluğu (Rack Power Density) gereksinimleri.
   * xAI Colossus (100.000 sıvı soğutmalı H100) kümesi analizi.
4. **[Küresel Tedarik Zinciri ve TCO Analizi](file:///G:/Diğer bilgisayarlar/Dizüstü Bilgisayarım/github repolarım/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi/docs/supply_chain_and_cost.md)**
   * TSMC CoWoS paketleme kısıtları ve çip üretimindeki darboğazlar.
   * Satın alma (CAPEX) ile bulut kiralama (OPEX) TCO karşılaştırması.
   * AMD Instinct MI300X, Google TPU v5p ve Intel Gaudi 3 alternatifleri.
5. **[Yazılım Çekirdekleri, Triton ve FlashAttention-3](file:///G:/Diğer bilgisayarlar/Dizüstü Bilgisayarım/github repolarım/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi/docs/software_kernels_and_triton.md)**
   * CUDA C/C++ diline alternatif OpenAI Triton programlama dili.
   * HBM ve SRAM bellek gecikmelerini aşan FlashAttention-1/2/3 mekanizmaları.
   * H100 donanım özellikleri (WGMMA, TMA) ve Kernel Fusion (çekirdek birleştirme).

---

## 🤖 Modeller ve H100 Kullanımları

Sektördeki öncü yapay zeka şirketleri, frontier (sınır) modellerini eğitmek ve çalıştırmak için devasa H100 kümeleri (clusters) kurmaktadır.

| Şirket / Girişim | Model Ailesi | Tahmini H100 / GPU Küme Büyüklüğü |
| :--- | :--- | :--- |
| **Meta** | Llama 3 & Llama 4 | ~350,000 (2024 sonu hedefi, toplamda 600k eşdeğeri GPU) |
| **Microsoft / OpenAI** | GPT-4 / GPT-5 (Orion) | 24,000 - 50,000 (Tek bir eğitim kümesi için) |
| **xAI (Elon Musk)** | Grok 2 / Grok 3 | 100,000 (Memphis Colossus sıvı soğutmalı küme) |
| **Google** | Gemini Serisi | Kendi TPU'larının yanında on binlerce H100 |
| **Anthropic** | Claude 3 / 3.5 | ~10,000 - 40,000 (AWS ve Google bulut altyapısı üzerinden) |

---

## ⚙️ Modeller H100'ü Ne Surette Kullanıyor?

Yapay zeka geliştiricileri H100 donanımını iki ana aşamada ve farklı mimari yapılarda kullanır:

### 1. Eğitim (Pre-training & Fine-tuning)
* **Kombinasyon:** Modeller tek bir GPU'ya sığmadığı için **Tensor Paralelliği**, **Boru Hattı (Pipeline) Paralelliği** ve **Veri Paralelliği** (DeepSpeed, Megatron-LM, FSDP vb.) kullanılır.
* **Süre:** Trilyonlarca parametreye sahip modellerin eğitimi, binlerce H100 GPU'su üzerinde **3 ila 6 ay** arasında kesintisiz sürer.
* **Hassasiyet:** FP8 (Floating Point 8) veri formatı kullanılarak bellek tasarrufu sağlanır ve eğitim hızlandırılır.

### 2. Çıkarım (Inference & Serving)
* **Canlı Dağıtım:** Eğitilen modeller kullanıcı taleplerini yanıtlamak için bulut sunucularına yerleştirilir.
* **Kümeleme:** Büyük modeller (örneğin Llama 3 405B), düşük gecikme süresi (latency) sağlamak için genellikle **8'li H100 HGX** düğümlerinde (node) çalıştırılır.

---

## 🏢 H100 Sağlayıcıları ve Sağlama Yöntemleri

Nvidia H100 GPU'larına erişim doğrudan satın alma veya bulut üzerinden kiralama şeklinde gerçekleşir.

### A. Bulut Servis Sağlayıcıları (Hyperscalers)
En büyük H100 havuzlarına sahip olan ve saatlik/yıllık kiralama yapan firmalar:
* **Microsoft Azure:** OpenAI'ın ana altyapısıdır ve kurumsal firmalara ND H100 v5 serisi sunar.
* **Amazon Web Services (AWS):** Amazon EC2 P5 örnekleri ile H100 kümeleri sağlar.
* **Google Cloud Platform (GCP):** A3 GPU bilgisayarları ile H100 hizmeti verir.
* **Oracle Cloud Infrastructure (OCI):** Uygun fiyatlı çıplak metal (bare-metal) H100 kümeleriyle Cohere ve xAI gibi firmalar tarafından tercih edilmiştir.

### B. Yapay Zekaya Özgü Bulut Sağlayıcıları (AI-First Clouds)
Sadece GPU kiralamaya odaklanan, daha esnek ve genellikle daha ucuz alternatifler:
* **CoreWeave:** Nvidia'nın doğrudan desteklediği ve öncelikli donanım sağladığı en büyük GPU bulutudur.
* **Lambda Labs:** Yapay zeka araştırmacıları için optimize edilmiş GPU bulutu.
* **Lambda, RunPod, Massed Compute:** Kısa süreli ve esnek projeler için H100 sağlayan diğer oyuncular.

---

## 🚀 Donanım Özellikleri: Neden H100?

Nvidia H100 (Hopper mimarisi), bir önceki nesil A100'e kıyasla yapay zeka iş yüklerinde muazzam bir sıçrama sağlamıştır:
* **Transformer Motoru:** FP8 ve FP16 hassasiyetlerini dinamik ayarlayarak LLM eğitimini 4 kata kadar hızlandırır.
* **NVLink 4:** GPU'lar arasında saniyede 900 GB bant genişliği sunarak devasa modellerin tek bir GPU gibi senkronize çalışmasını sağlar.
* **HBM3 Bellek:** Saniyede 3 TB'ın üzerinde bellek bant genişliği ile veri darboğazlarını engeller.

---

## 🌐 Küresel Tedarik Zinciri ve Darboğazlar

H100 üretimi, yüksek hassasiyetli litografi makineleri ve ileri seviye paketleme tekniklerine bağımlı olduğundan dolayı ciddi kısıtlarla karşı karşıyadır:
1. **CoWoS Paketleme Sınırı:** Çiplerin logic birimi ile yüksek hızlı belleklerin (HBM) yan yana yerleştirildiği **Tayvan merkezli TSMC CoWoS** hatları, küresel çip talebini karşılamada ana tıkanıklık noktasıdır.
2. **ASML Monopolü:** Gelişmiş yarıiletkenlerin basımında kullanılan EUV litografi cihazları sadece Hollandalı ASML tarafından üretilir, dolayısıyla kapasite artışı doğrudan ASML cihaz tedariğine endekslidir.

---

## 💰 Altyapı Maliyet Yapısı (TCO Analizi)

Kendi donanımını satın alan (CAPEX) bir kuruluş ile buluttan kiralayan (OPEX) bir kuruluşun maliyet karşılaştırması:
* **CAPEX TCO (3 Yıllık):** 8'li H100 HGX sunucu, Mellanox InfiniBand Quantum-2 switch'leri, colocation veri merkezi alanı, 3 yıllık elektrik gücü (1.3 PUE ile ~350,000 kWh) ve operasyon ekibi maliyeti dahil yaklaşık **~460.000 USD**'ye denk gelmektedir.
* **OPEX TCO (3 Yıllık Kiralama):** Uzun vadeli taahhütle saatlik GPU başına ~$2.00 üzerinden sunucu kiralandığında maliyet **~420.000 USD** civarındadır. Kısa vadeli kiralama durumunda bu bedel **$600.000 - $840.000 USD** arasına tırmanabilmektedir.

---

## 🧬 Gelişmiş Yazılım Çekirdekleri ve Triton

H100'ün donanımsal potansiyelini tam olarak kullanmak için modern yazılım kütüphaneleri ve programlama dilleri geliştirilmiştir:
* **OpenAI Triton:** CUDA C/C++ yazma ihtiyacını ortadan kaldırarak GPU programlamayı blok tabanlı hale getiren Python entegreli bir dildir.
* **FlashAttention-3:** H100'ün yeni **TMA (Tensor Memory Accelerator)** ve **WGMMA** donanım motorlarını doğrudan kullanarak bellek okuma/yazma gecikmelerini tamamen işlem esnasında gizleyen en gelişmiş dikkat hesaplama algoritmasıdır. FP8 desteğiyle dikkat hesaplamalarını 700 TFLOPS'un üzerinde hızlandırır.

---

## 🛠️ Katkıda Bulunma

Bu araştırma deposu topluluk katkılarına açıktır. Yeni model verileri veya sağlayıcı güncellemeleri için lütfen bir **Pull Request (PR)** gönderin veya **Issue** açın.

---

<!-- ARAT-DYNAMICS-BRAND -->
<div align="center">

<h3>Nvidia H100 Yapay Zeka Altyapısı Araştırması — YAPAY ZEKA</h3>

<p>
  <i>Akıllı sistemler, veri ve geleceğin teknolojileri için geliştirilen öncü çalışma.</i>
</p>

<p>
  <a href="https://github.com/ARAT-DYNAMICS">
    <img src="https://img.shields.io/badge/ARAT_DYNAMICS-ENGINEERING-0B1F3A?style=for-the-badge" alt="Arat Dynamics Engineering" />
  </a>
  <a href="https://github.com/bahattinyunus/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi#readme">
    <img src="https://img.shields.io/badge/PROJECT%20FOCUS-YAPAY%20ZEKA-C8102E?style=for-the-badge" alt="PROJECT FOCUS: YAPAY ZEKA" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/OPEN_SOURCE-ARAT_DYNAMICS-1E293B?style=for-the-badge" alt="Open source by Arat Dynamics" />
  </a>
</p>

<p>
  <strong>Building What Comes Next</strong><br/>
  <sub>Tasarım &amp; Mühendislik: <a href="https://github.com/ARAT-DYNAMICS"><strong>Arat Dynamics</strong></a> &nbsp;·&nbsp; <a href="https://github.com/bahattinyunus"><strong>Bahattin Yunus ÇETİN</strong></a></sub>
</p>

<p>
  <sub><a href="https://github.com/bahattinyunus/Nvidia-H100-Yapay-Zeka-Altyapisi-Arastirmasi#readme">↑ Başa Dön</a></sub>
</p>

</div>
<!-- /ARAT-DYNAMICS-BRAND -->
