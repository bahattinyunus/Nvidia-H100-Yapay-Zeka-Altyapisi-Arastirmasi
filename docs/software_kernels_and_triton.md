# Gelişmiş GPU Çekirdekleri (Kernels), Triton & FlashAttention-3

Büyük Dil Modellerinin (LLM) eğitim ve çıkarım hızını belirleyen en önemli unsurlardan biri, matematiksel işlemlerin GPU donanımı (özellikle H100 Tensor Cores ve SRAM/HBM bellek katmanları) üzerinde ne kadar verimli yürütüldüğüdür. Bu belgede, modern yapay zeka yazılım yığınında performansı optimize eden gelişmiş çekirdek (kernel) teknolojileri ele alınmaktadır.

---

## 1. Triton Programlama Dili

Geleneksel olarak, en yüksek performanslı GPU çekirdeklerini yazmak için Nvidia'nın **CUDA C/C++** dili kullanılır. Ancak CUDA yazmak; bellek hizalaması, thread (iş parçacığı) senkronizasyonu ve donanım mimarisi detayları nedeniyle son derece zor ve hata yapmaya müsaittir.

OpenAI tarafından geliştirilen **Triton**, bu zorluğu aşmak için tasarlanmış açık kaynaklı bir dildir ve derleyicidir.

* **Blok Tabanlı Programlama (Block-Based Programming):** Triton, geliştiricilerin thread düzeyinde değil, **blok (tile)** düzeyinde düşünmesini sağlar. Örneğin, bir matris çarpımını (GEMM) 2D bloklar halinde tanımlarsınız.
* **Otomatik Optimizasyon:** Triton derleyicisi, yazılan kodu otomatik olarak analiz eder ve aşağıdaki işlemleri donanım düzeyinde kendisi optimize eder:
  - Global bellekten (HBM) paylaşılan belleğe (SRAM) verilerin verimli taşınması (coalesced memory access).
  - Sunucu içi thread senkronizasyonlarının (`__syncthreads()`) otomatik eklenmesi.
  - Kayıtçı (register) atamaları ve işlem boru hatlarının çakışmasını engelleme (pipelining).
* **Derleme Süreci:** Python tabanlı yazılan Triton kodu, derleyici tarafından **LLVM IR** ve ardından Nvidia'nın assembly dili olan **PTX** koduna dönüştürülür. H100 üzerinde çalışırken Hopper mimarisinin tüm donanım komutlarını doğrudan kullanabilir.

---

## 2. FlashAttention Teknolojisi ve Nesilleri

Transformer mimarisinin en büyük darboğazı, dizilim uzunluğunun (context length) karesiyle (\(O(N^2)\)) ölçeklenen Self-Attention mekanizmasıdır. Dikkat matrisinin (Softmax matrisi) bellekte kapladığı yer ve HBM ile SRAM arasındaki transfer hızı ana tıkanma noktasıdır.

Tri Dao ve arkadaşları tarafından geliştirilen **FlashAttention**, bellek bant genişliği darboğazını çözmek için tasarlanmıştır.

```mermaid
graph LR
    A["HBM (High Bandwidth Memory - 80GB)"] -- "Yavaş Transfer (Darboğaz)" --> B["SRAM (On-Chip Memory - 50MB)"]
    B -- "Çok Hızlı (Matris Çarpımları)" --> C["H100 Tensor Cores"]
    
    style B fill:#f9f,stroke:#333,stroke-width:2px
    style C fill:#bbf,stroke:#333,stroke-width:2px
```

### A. FlashAttention-1 (Tiling Yöntemi)
* **Mantık:** Büyük \(N \times N\) boyutundaki dikkat matrisinin tamamını HBM bellek üzerinde oluşturmak yerine, veriyi küçük bloklar (tiles) halinde HBM'den GPU'nun çip üstü hızlı SRAM belleğine yükler.
* **Çalışma Şekli:** SRAM içinde Softmax hesaplamalarını kısmi olarak yapar (çevrimiçi softmax güncellemesi - online softmax) ve nihai sonucu HBM'e yazar. Bu sayede HBM bellek transferi (okuma/yazma) miktarı dramatik şekilde azalır ve hız 2-4 kat artar.

### B. FlashAttention-2 (Warp Zamanlaması & Bölümleme)
* **Geliştirmeler:** İş yükü paylaşımı (warp partitioning) optimize edilmiş ve matris çarpım birimleri (Tensor Cores) üzerindeki atıl süreler azaltılmıştır.
* **Sonuç:** GPU kullanım oranını (utilization) A100 ve H100 üzerinde teorik tavan sınırının %70'inden fazlasına çıkararak işlem hızını FA1'e göre neredeyse iki katına çıkarmıştır.

### C. Hopper Mimarisine Özel: FlashAttention-3
H100 GPU'sunun (Hopper) donanımsal yeteneklerini tam anlamıyla sömürmek amacıyla FlashAttention-3 geliştirilmiştir. Temel yenilikleri şunlardır:

1. **WGMMA (Warp Group Matrix Multiply and Accumulate):** Hopper mimarisinde sunulan yeni bir donanım komutudur. Warp gruplarını (128 thread) tek bir işlem birimi gibi eşzamanlı matris çarpımına yönlendirir. FA3 bu komutu doğrudan kullanır.
2. **TMA (Tensor Memory Accelerator):** H100'de bulunan özel bir donanımsal bellek kontrolcüsüdür. Register (kayıtçı) birimlerini meşgul etmeden, verileri HBM'den SRAM'e arka planda asenkron olarak taşır. FA3, işlem (computation) yapılırken bir sonraki bloğun verisini TMA ile asenkron yükleyerek bellek transfer gecikmesini tamamen gizler (pipelining).
3. **FP8 Desteği:** FA3, FP8 hassasiyetinde çalışacak şekilde tasarlanmıştır. H100'ün Transformer Engine birimiyle entegre olarak, dikkat hesaplamalarını FP8 formatında saniyede 700 TFLOPS'un üzerinde bir hızla yürütebilir.

---

## 3. Kernel Fusion (Çekirdek Birleştirme)

GPU'lar büyük matris çarpımlarında (GEMM) çok hızlıdır, ancak aradaki küçük işlemler (aktivasyon fonksiyonları, LayerNorm, bias ekleme vb.) bellek bant genişliği sınırlamaları nedeniyle sistemi yavaşlatır.

* **Sorun:** GEMM sonrasında veriyi HBM'e yazıp, ardından aktivasyon (örneğin GELU) çeken ayrı bir çekirdek çalıştırmak ve tekrar HBM'e yazmak ciddi bir zaman kaybıdır.
* **Çözüm (Kernel Fusion):** Bu ardışık işlemler tek bir GPU çekirdeğinde birleştirilir. Matris çarpımı SRAM içinde bittiği an, veri HBM'e gitmeden doğrudan aynı thread'ler tarafından aktivasyon ve LayerNorm hesaplamalarından geçirilir ve sadece nihai çıktı HBM'e yazılır.
* **H100'de Kullanımı:** PyTorch 2.x derleyicisi (TorchInductor) ve DeepSpeed gibi optimizasyon kütüphaneleri, kod derlenirken bu birleştirmeleri (fusion) otomatik olarak gerçekleştirerek H100'ün HBM3 bant genişliğinden tasarruf sağlar.
