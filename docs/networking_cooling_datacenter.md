# Veri Merkezi Ağ Yapısı (Networking), Soğutma ve Güç Altyapısı

Modern LLM'lerin binlerce H100 GPU üzerinde eğitilmesi, sadece GPU'ların performansına değil, veri merkezinin ağ (networking), soğutma ve güç dağıtım altyapısının kalitesine de doğrudan bağlıdır. Çok sayıda sunucunun senkronize çalışması için saniyelik mikro gecikmeler dahi büyük performans kayıplarına yol açabilir.

---

## 1. Yüksek Başarımlı Yapay Zeka Ağ Yapıları (High-Performance AI Networking)

GPU'ların kendi aralarındaki iletişim (east-west traffic), sunucu içindeki yüksek hızlı NVLink'e ek olarak, sunucular arasında yüksek hızlı ağ kartları (NIC) ve anahtarlar (switches) üzerinden gerçekleştirilir.

### A. InfiniBand vs. RoCEv2 (RDMA over Converged Ethernet)

| Özellik | InfiniBand (NDR / 400G) | RoCEv2 (RDMA over Ethernet) |
| :--- | :--- | :--- |
| **Protokol Kökeni** | HPC / AI için özel tasarlanmış | Standart Ethernet tabanlı |
| **Gecikme Süresi (Latency)** | Çok Düşük (< 1 mikrosaniye) | Düşük (Kuyruk ve paket kayıplarına bağlı) |
| **Paket Kaybı Toleransı** | Kayıpsız (Lossless by design) | Paket kaybı olabilir (PFC ve ECN gerektirir) |
| **Yönetim Karmaşıklığı** | Özel donanım ve yönetim bilgisi ister | Mevcut Ethernet ağ ekipleri tarafından yönetilebilir |
| **Maliyet** | Yüksek | Orta - Düşük |
| **Pazar Tercihi** | OpenAI, Meta (Frontier modelleri için IB kullanır) | Bulut sağlayıcıları (Azure, AWS, OCI) ve bazı AI-first bulutlar |

### B. Nvidia Quantum-2 InfiniBand Anahtarları
Nvidia'nın **Quantum-2** platformu, H100 kümelerinin standart ağ altyapısıdır:
* **400 Gbps (NDR):** Her bir port saniyede 400 Gbps veri transferini destekler.
* **SHARPv3 (Scalable Hierarchical Aggregation and Reduction Protocol):** Gradyan senkronizasyonunda (All-Reduce vb.) ağ üzerindeki paket birleştirme ve matematiksel işlemleri doğrudan switch üzerindeki donanımla yapar. Bu sayede veri GPU'ya geri dönmeden ağda işlenerek ağ yükü %50'ye yakın azaltılır.

---

## 2. Güç Tüketimi ve Yoğunluğu (Power Density)

Tek bir H100 SXM5 GPU tam yük altında **700 Watt** güç çeker. 8 adet H100 içeren tek bir HGX sunucusu (iki adet CPU, bellekler, ağ kartları ve NVSwitch'ler dahil) **10 kW ila 10.2 kW** arasında güç tüketir.

* **Kabin Yoğunluğu (Rack Density):** Klasik veri merkezlerinde kabin başına güç tüketimi 5-15 kW arasındayken, H100 sunucuları yerleştirilen bir yapay zeka kabini (örneğin 4 adet HGX sunucusu yerleştirilmişse) **40 kW ila 50 kW** üzerinde güç çeker. Yeni nesil sistemlerde (Blackwell) bu değer kabin başına **100 kW ila 120 kW** seviyelerine çıkmaktadır.
* **PUE (Power Usage Effectiveness):** Veri merkezinin toplam çektiği gücün, sadece bilişim donanımına (GPU/CPU) giden güce oranıdır. PUE değerinin 1.2 - 1.3 civarında tutulması yüksek enerji verimliliği anlamına gelir.

---

## 3. Soğutma Altyapısı: Hava Soğutma vs. Sıvı Soğutma

H100 GPU'larının yüksek ısıl gücü, klasik fanlı hava soğutma sınırlarını zorlamaktadır.

### A. Hava Soğutma (Air Cooling)
* Hava soğutmalı kabinlerde sunucular ön taraftan soğuk havayı çeker, arka tarafa sıcak havayı üfler.
* Kabin gücü 40 kW üzerine çıktığında, sadece hava kullanarak soğutma yapmak aşırı gürültülü devasa fanlar ve çok yüksek enerji tüketimi gerektirir (PUE artar).

### B. Sıvı Soğutma (Liquid Cooling)
* **Direct-to-Chip (Doğrudan Çipe):** GPU ve CPU'ların üzerine monte edilen bakır blokların (cold plates) içerisinden özel bir soğutucu sıvı (su-glikol karışımı) geçirilir. Sıvı, ısıyı havadan 24 kat daha hızlı iletir.
* **Rear-Door Heat Exchangers (RDHx):** Sunucu kabininin arka kapısına yerleştirilen sulu radyatörler yardımıyla sıcak hava kabinden çıkmadan soğutulur.
* **Verimlilik:** Sıvı soğutma, fan kullanımını azalttığı ve chiller sistemlerini optimize ettiği için veri merkezi PUE oranını **1.1'in altına** indirebilir.

---

## 4. Gerçek Dünya Örneği: xAI Colossus Kümesi

Elon Musk'ın kurduğu **xAI**, grok modellerini eğitmek amacıyla Memphis, Tennessee'de dünyanın en büyük sıvı soğutmalı yapay zeka süper bilgisayarlarından biri olan **Colossus** kümesini inşa etmiştir.

* **Donanım Hacmi:** **100.000 adet sıvı soğutmalı H100 SXM5 GPU** tek bir veri merkezinde bir araya getirilmiştir.
* **Hızlı Kurulum:** Proje, sıfırdan sistemlerin çalışır hale getirilmesine kadar sadece **19 gün** gibi rekor bir sürede kurulmuştur.
* **Altyapı İş Ortağı:** **Supermicro**, özel sıvı soğutmalı kabin tasarımı ve sunucu entegrasyonu ile bu projenin donanım sağlayıcısı olmuştur.
* **Güç İhtiyacı:** Kümenin tamamı aktif çalıştığında 100 MW'ın üzerinde elektrik gücüne ihtiyaç duymaktadır.
