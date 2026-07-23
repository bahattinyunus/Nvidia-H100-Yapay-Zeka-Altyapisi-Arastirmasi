# LLM Paralelleştirme Yöntemleri & H100 Yazılım Optimizasyonları

Büyük Dil Modelleri (LLM) milyarlarca parametreye sahip olduklarından, tek bir H100 GPU'nun 80 GB'lık fiziksel bellek sınırına sığmazlar. Örneğin, 70B parametreli bir model 16-bit (FP16/BF16) hassasiyetinde sadece ağırlıklar için 140 GB bellek gerektirir; eğitim sırasındaki gradyanlar, optimizasyon durumları ve aktivasyon bellekleri de eklendiğinde bu miktar 1 TB'ı aşar. Bu durum, modellerin yüzlerce veya binlerce GPU arasında akıllıca paylaştırılmasını (paralelleştirilmesini) zorunlu kılar.

---

## 1. Dağıtık Eğitim Paralelleştirme Yöntemleri

Yapay zeka mühendisleri, H100 kümelerinde modelleri eğitirken genellikle aşağıdaki paralelleştirme tekniklerinin bir kombinasyonunu (3D Paralellik) kullanırlar.

### A. Veri Paralelliği (Data Parallelism - DP & DDP)
* **Prensip:** Modelin tam bir kopyası her GPU'ya yüklenir. Eğitim veri kümesi GPU sayısına bölünerek her GPU'ya farklı veri grupları (batches) verilir.
* **Çalışma Şekli:** Her GPU kendi veri grubuyla ileri geçiş (forward pass) yapar ve kendi yerel gradyanlarını hesaplar. Geri geçişten (backward pass) sonra, tüm GPU'lardaki gradyanlar yüksek hızlı ağ (All-Reduce işlemi) üzerinden senkronize edilir ve ağırlıklar güncellenir.
* **H100 Optimizasyonu:** H100'ün NVLink bağlantısı, gradyan senkronizasyonu (All-Reduce) için gerekli yüksek bant genişliğini sağlayarak ağ darboğazını minimuma indirir.

### B. Tensor Paralelliği (Tensor Parallelism - TP)
* **Prensip:** Tek bir katmandaki (örneğin Attention veya MLP bloklarındaki) matris çarpımları satır veya sütun bazında bölünerek aynı anda farklı GPU'larda hesaplanır.
* **Kullanım Yeri:** Genellikle bir sunucu içi (düğüm içi - intra-node) GPU'lar arasında uygulanır. Bunun nedeni, her katmanda GPU'lar arasında çok sık ve düşük gecikmeli veri senkronizasyonu gerekmesidir.
* **Popüler Kütüphane:** Nvidia'nın **Megatron-LM** kütüphanesi tensor paralelleştirmesinin standart uygulamasını içerir.

### C. Boru Hattı Paralelliği (Pipeline Parallelism - PP)
* **Prensip:** Model katmanları (örneğin 80 katmanlı bir modelin her 10 katmanı) sırasıyla farklı GPU'lara bölünür.
* **Çalışma Şekli:** Veri ilk GPU grubunda işlenir, elde edilen ara çıktılar (activations) bir sonraki GPU grubuna aktarılır. Bu süreç zincirleme devam eder.
* **Kabarcık (Bubble) Sorunu:** Bazı GPU'lar veri beklerken boşta kalabilir. GPipe ve 1F1B (One Forward, One Backward) gibi zamanlama algoritmalarıyla bu bekleme süreleri minimize edilir.

### D. Fully Sharded Data Parallelism (FSDP) & ZeRO
Microsoft'un **ZeRO (Zero Redundancy Optimizer)** teknolojisi ve PyTorch'un **FSDP** motoru, bellek tasarrufunda çığır açmıştır:
* **ZeRO-1:** Optimizasyon durumları (optimizer states - Adam için momentum ve varyans) GPU'lar arasında paylaştırılır.
* **ZeRO-2:** Optimizasyon durumlarına ek olarak gradyanlar da paylaştırılır.
* **ZeRO-3:** Model parametreleri (ağırlıklar) da dahil olmak üzere her şey paylaştırılır. Bir GPU ileri veya geri hesaplama yaparken, o katmana ait ağırlıkları diğer GPU'lardan hızlıca çeker, işlemi yapar ve ardından belleği boşaltır.

---

## 2. 8x H100 HGX Kart Topolojisi

Nvidia'nın standart **HGX H100** kart tasarımı, tek bir anakart üzerinde 8 adet H100 SXM5 GPU'yu bir araya getirir.

* **Tam Örgü NVLink Bağlantısı:** Sunucu içindeki 8 GPU, birbirleriyle doğrudan NVLink 4 hatları üzerinden haberleşir. Arada 4 adet NVSwitch çipi bulunur.
* **Topoloji Avantajı:** Herhangi bir GPU, diğer 7 GPU'nun herhangi biriyle saniyede çift yönlü 900 GB hızla doğrudan haberleşebilir. Bu sayede düğüm içi Tensor Paralelliği (TP=8) neredeyse sıfır gecikme kaybıyla çalışır.

---

## 3. Çıkarım (Inference) ve Servis Optimizasyonları

Eğitilen modellerin yayına alınması (serving), eğitimden farklı darboğazlara sahiptir (özellikle bellek bant genişliği sınırlamaları). H100'den maksimum çıkarım verimi almak için modern yazılım motorları kullanılır.

### A. vLLM ve PagedAttention
Geleneksel çıkarımda, her kullanıcının oluşturduğu Key-Value (KV) değerleri için bellekte statik ve ardışık yer ayrılır (KV-Cache). Bu durum bellek israfına (fragmantasyon) yol açar.
* **PagedAttention:** İşletim sistemlerindeki sanal bellek sayfalamasına benzer şekilde, KV değerlerini bellekte dağınık alanlarda (sayfalar halinde) saklar.
* **Sonuç:** Bellek israfını %96'dan %4'ün altına indirir. H100 GPU'larının eşzamanlı olarak 2-4 kat daha fazla batch size (istek sayısı) işlemesine olanak tanır.

### B. TensorRT-LLM ve In-Flight Batching
Nvidia tarafından optimize edilen **TensorRT-LLM**, H100 donanımına doğrudan hitap eder:
* **In-Flight Batching (Dinamik Yığınlama):** Geleneksel batching'de, batch içerisindeki en uzun yanıt bitene kadar tüm istekler bekler. In-Flight Batching ise biten istekleri anında batch'ten çıkarıp yeni gelen istekleri batch'e ekler.
* **FP8 Desteği:** TRT-LLM, H100'ün Transformer Engine yeteneğini kullanarak FP8 kuantizasyonunda yüksek doğrulukta çalışır ve bellek ihtiyacını yarıya indirir.
