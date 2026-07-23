#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Nvidia H100 LLM Altyapı ve Gereksinim Tahmin Aracı
Bu araç, belirtilen model boyutu ve veri kümesi hacmine göre LLM eğitim ve çıkarım (inference)
süreçlerinin H100 GPU ihtiyaçlarını, süresini, maliyetini ve enerji tüketimini tahmin eder.
"""

import sys
import argparse
import math

# Windows terminal compatibility for unicode printing
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
except Exception:
    pass


# Nvidia H100 SXM5 Teknik Özellikleri
H100_SXM5_FP8_FLOPS = 1979e12  # 1,979 TFLOPS (Dense FP8 Tensor Core)
H100_SXM5_FP16_FLOPS = 989e12   # 989 TFLOPS (Dense FP16 Tensor Core)
H100_SXM5_MEM_GB = 80           # 80 GB HBM3 Bellek
H100_SXM5_BANDWIDTH_GB = 3350   # 3,350 GB/s Bellek Bant Genişliği
H100_SXM5_TDP_WATTS = 700       # 700W SXM5 Güç Tüketimi

# Model Yapılandırma Şablonları (Presets)
MODEL_PRESETS = {
    "llama3-8b": {
        "name": "Llama 3 8B",
        "params": 8.03,
        "layers": 32,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
    },
    "llama3-70b": {
        "name": "Llama 3 70B",
        "params": 70.6,
        "layers": 80,
        "heads": 64,
        "kv_heads": 8,
        "head_dim": 128,
    },
    "llama3-405b": {
        "name": "Llama 3 405B",
        "params": 405.0,
        "layers": 126,
        "heads": 128,
        "kv_heads": 8,
        "head_dim": 128,
    },
    "mistral-7b": {
        "name": "Mistral 7B",
        "params": 7.24,
        "layers": 32,
        "heads": 32,
        "kv_heads": 8,
        "head_dim": 128,
    },
    "custom": {
        "name": "Özel Model",
        "params": 0.0,
        "layers": 0,
        "heads": 0,
        "kv_heads": 0,
        "head_dim": 0,
    }
}


def print_banner():
    print("=" * 70)
    print("      Nvidia H100 Yapay Zeka Altyapısı & LLM Tahminleyici (Estimator)     ")
    print("=" * 70)


def calculate_training(params_b, tokens_t, num_gpus, mfu, gpu_cost, pue):
    """
    Eğitim süreçleri için tahmin hesabı yapar.
    
    params_b: Milyar cinsinden parametre sayısı (örn. 70.0)
    tokens_t: Trilyon cinsinden token sayısı (örn. 15.0)
    num_gpus: Kümedeki H100 sayısı
    mfu: Model FLOPs Verimliliği (% olarak, örn. 40.0)
    gpu_cost: Saatlik GPU kiralama ücreti (USD, örn. 3.0)
    pue: Veri merkezi PUE değeri (örn. 1.3)
    """
    P = params_b * 1e9
    T = tokens_t * 1e12
    
    # 1 token eğitmek için gereken işlem sayısı (forward + backward) = 6 * P FLOPs
    total_flops = 6 * P * T
    
    # H100 SXM5 FP8 dense FLOP kapasitesi
    flops_per_gpu_sec = H100_SXM5_FP8_FLOPS * (mfu / 100.0)
    
    # Toplam GPU saniye ve saat gereksinimi
    total_gpu_seconds = total_flops / flops_per_gpu_sec
    total_gpu_hours = total_gpu_seconds / 3600
    
    # Küme büyüklüğüne göre süre
    cluster_seconds = total_gpu_seconds / num_gpus
    cluster_days = cluster_seconds / (3600 * 24)
    
    # Enerji Tüketimi
    # H100 GPU Watt tüketimi + veri merkezi soğutma ve diğer altyapı çarpanı (PUE)
    total_energy_kwh = (total_gpu_hours * H100_SXM5_TDP_WATTS / 1000) * pue
    
    # Karbon salınımı tahmini (0.385 kg CO2/kWh ortalama)
    carbon_emissions_tco2 = (total_energy_kwh * 0.385) / 1000
    
    # Maliyet
    total_cost_usd = total_gpu_hours * gpu_cost
    
    print("\n[📊 EĞİTİM (TRAINING) ANALİZİ VE TAHMİNLERİ]")
    print("-" * 50)
    print(f"Model Boyutu              : {params_b:.2f} Milyar Parametre (B)")
    print(f"Veri Kümesi Hacmi         : {tokens_t:.2f} Trilyon Token (T)")
    print(f"H100 SXM5 GPU Sayısı      : {num_gpus} adet")
    print(f"Model FLOP Verimliliği    : %{mfu:.1f} (MFU)")
    print(f"Veri Merkezi PUE Oranı    : {pue:.2f}")
    print(f"GPU Saatlik Ücreti        : ${gpu_cost:.2f}")
    print("-" * 50)
    print(f"Toplam Gereken İşlem Gücü : {total_flops / 1e24:.3f} YottaFLOPs (1e24)")
    print(f"Toplam H100 GPU-Saat      : {total_gpu_hours:,.1f} GPU-saat")
    print(f"Toplam H100 GPU-Gün       : {total_gpu_hours / 24:,.1f} GPU-gün")
    print(f"Eğitim Süresi (Tahmini)   : {cluster_days:.2f} gün ({cluster_days / 30.4:.2f} ay)")
    print(f"Tahmini Enerji Tüketimi   : {total_energy_kwh:,.0f} kWh")
    print(f"Tahmini Karbon Ayak İzi   : {carbon_emissions_tco2:,.2f} Ton CO2e")
    print(f"Tahmini Altyapı Maliyeti  : ${total_cost_usd:,.2f}")
    print("-" * 50)
    
    # Küme büyüklüğüne göre öneriler
    if cluster_days > 180:
        print("⚠️ UYARI: Bu küme büyüklüğü ile eğitim 6 aydan uzun sürecektir. GPU sayısını artırmayı düşünebilirsiniz.")
    elif cluster_days < 5:
        print("💡 ÖNERİ: Eğitim çok kısa sürüyor. Daha küçük bir GPU kümesiyle veya daha büyük bir veri kümesiyle optimize edebilirsiniz.")


def calculate_inference(preset_name, params_b, layers, heads, kv_heads, head_dim, precision, batch_size, context_len, num_requests):
    """
    Çıkarım (Inference) süreçleri için bellek ve throughput hesabı yapar.
    """
    # Hassasiyete göre parametre başına bayt boyutu
    bytes_per_param = 2.0  # FP16/BF16 varsayılan
    if precision == "FP8" or precision == "INT8":
        bytes_per_param = 1.0
    elif precision == "INT4":
        bytes_per_param = 0.5
        
    # Model ağırlıklarının bellek boyutu (GB)
    weights_mem = params_b * bytes_per_param
    
    # KV Cache boyutu hesabı (GQA - Grouped Query Attention uyumlu)
    # KV Cache = 2 (Key ve Value) * layers * kv_heads * head_dim * bytes_per_param * context_len * batch_size
    # Sonuç bayt cinsinden olacağı için 1e9'a bölerek GB elde ederiz.
    kv_cache_mem = (2 * layers * kv_heads * head_dim * bytes_per_param * context_len * batch_size) / 1e9
    
    # Toplam bellek ihtiyacı (+ %20 sistem, aktivasyon ve CUDA bağlamı payı)
    system_overhead_multiplier = 1.2
    total_mem_needed = (weights_mem + kv_cache_mem) * system_overhead_multiplier
    
    # Gerekli H100 GPU sayısı (H100 SXM5 80GB)
    # Tensor paralelliği nedeniyle genellikle 2'nin güçleri veya 8'in katları tercih edilir
    raw_gpus_needed = total_mem_needed / H100_SXM5_MEM_GB
    
    if raw_gpus_needed <= 1:
        gpus_recommended = 1
    elif raw_gpus_needed <= 2:
        gpus_recommended = 2
    elif raw_gpus_needed <= 4:
        gpus_recommended = 4
    elif raw_gpus_recommended_val := raw_gpus_needed <= 8:
        gpus_recommended = 8
    else:
        gpus_recommended = math.ceil(raw_gpus_needed / 8) * 8
        
    # Bellek bant genişliği sınırı altında teorik token üretim hızı (Memory Bandwidth Bound - Küçük batch'ler için geçerli)
    # 1 token üretmek için tüm model ağırlıklarının bellekten okunması gerekir.
    # Throughput (tokens/sec) = (Bellek Bant Genişliği * GPU Sayısı) / Model Ağırlık Boyutu
    theoretical_max_tok_per_sec = (H100_SXM5_BANDWIDTH_GB * gpus_recommended) / weights_mem
    
    # Batch size ile çarpılarak toplam sistem throughput'u tahmin edilir
    system_throughput = min(theoretical_max_tok_per_sec * batch_size * 0.8, 100000) # compute sınırı ve verimlilik kaybı (%80) ekledik
    
    print("\n[🔮 ÇIKARIM (INFERENCE) ANALİZİ VE TAHMİNLERİ]")
    print("-" * 50)
    print(f"Model Şablonu            : {preset_name.upper()}")
    print(f"Model Boyutu             : {params_b:.2f} Milyar Parametre (B)")
    print(f"Veri Tipi Hassasiyeti    : {precision} ({bytes_per_param} bayt/parametre)")
    print(f"Batch Size (Yığın)       : {batch_size}")
    print(f"Context Boyutu (Tokens)  : {context_len}")
    print("-" * 50)
    print(f"Model Ağırlıkları Belleği: {weights_mem:.2f} GB")
    print(f"KV-Cache Belleği         : {kv_cache_mem:.2f} GB")
    print(f"Hesaplanan Toplam Bellek : {total_mem_needed:.2f} GB (+ %20 pay ile)")
    print(f"Min. Gerekli GPU (80GB)  : {raw_gpus_needed:.2f} GPU")
    print(f"Önerilen H100 GPU Sayısı : {gpus_recommended} GPU (Tensor Parallelism uyumlu)")
    print(f"Teorik Max Throughput    : {system_throughput:.1f} token/saniye (Sistem Geneli)")
    print(f"Kullanıcı Başına Hız     : {system_throughput / batch_size:.1f} token/saniye")
    print("-" * 50)
    print(f"Not: Çıkarım performansı vLLM veya TensorRT-LLM gibi optimize motorların")
    print(f"kullanımına, KV-Cache PagedAttention ayarlarına ve ağ gecikmelerine bağlıdır.")
    print("-" * 50)


def interactive_mode():
    print_banner()
    print("Lütfen yapmak istediğiniz analizi seçin:")
    print("1) LLM Eğitim (Training) İhtiyaç Tahmini")
    print("2) LLM Çıkarım (Inference) Sunucu & Bellek Tahmini")
    choice = input("Seçiminiz (1 veya 2): ").strip()
    
    if choice == "1":
        print("\n--- EĞİTİM ANALİZİ GİRDİLERİ ---")
        try:
            params_b = float(input("Model parametre sayısı (Milyar, örn. Llama-3-70B için 70): "))
            tokens_t = float(input("Eğitilecek veri kümesi boyutu (Trilyon Token, örn. 15): "))
            num_gpus = int(input("Kullanılacak H100 GPU sayısı (örn. 1024): "))
            mfu = float(input("Model FLOP Verimliliği % (Önerilen/Varsayılan %40 için 40): ") or 40.0)
            gpu_cost = float(input("Saatlik H100 kiralama maliyeti USD (Varsayılan $3.0 için 3): ") or 3.0)
            pue = float(input("Veri Merkezi PUE Çarpanı (Varsayılan 1.3 için 1.3): ") or 1.3)
            
            calculate_training(params_b, tokens_t, num_gpus, mfu, gpu_cost, pue)
        except ValueError:
            print("Hata: Lütfen geçerli sayısal değerler girin!")
            
    elif choice == "2":
        print("\n--- ÇIKARIM ANALİZİ GİRDİLERİ ---")
        print("Popüler Model Şablonları:")
        for k, v in MODEL_PRESETS.items():
            if k != "custom":
                print(f" - {k}: {v['name']} ({v['params']}B params, {v['layers']}L, {v['heads']}H, {v['kv_heads']} KV-H)")
        print(" - custom: Kendi değerlerinizi el ile girmek için")
        
        preset_key = input("Şablon seçin (varsayılan 'llama3-70b'): ").strip().lower() or "llama3-70b"
        
        if preset_key not in MODEL_PRESETS:
            print("Geçersiz şablon! 'custom' olarak devam ediliyor.")
            preset_key = "custom"
            
        preset = MODEL_PRESETS[preset_key]
        
        try:
            if preset_key == "custom":
                params_b = float(input("Model Parametre Sayısı (Milyar): "))
                layers = int(input("Katman (Layer) Sayısı: "))
                heads = int(input("Attention Heads Sayısı: "))
                kv_heads = int(input("Key-Value Heads Sayısı (MQA/GQA için, normal Multi-Head ise Attention Head sayısını girin): "))
                head_dim = int(input("Head Dimension (Varsayılan 128): ") or 128)
            else:
                params_b = preset["params"]
                layers = preset["layers"]
                heads = preset["heads"]
                kv_heads = preset["kv_heads"]
                head_dim = preset["head_dim"]
                
            precision = input("Veri Tipi Hassasiyeti (FP16, FP8, INT8, INT4) [Varsayılan FP8]: ").strip().upper() or "FP8"
            batch_size = int(input("Batch Size (Eşzamanlı Yığın Boyutu) [Varsayılan 16]: ") or 16)
            context_len = int(input("Context Uzunluğu (Input + Output Tokens) [Varsayılan 4096]: ") or 4096)
            
            calculate_inference(preset_key, params_b, layers, heads, kv_heads, head_dim, precision, batch_size, context_len, batch_size)
        except ValueError:
            print("Hata: Lütfen geçerli sayısal değerler girin!")
    else:
        print("Geçersiz seçim. Programdan çıkılıyor.")


def main():
    parser = argparse.ArgumentParser(description="Nvidia H100 LLM Altyapı ve Gereksinim Tahmin Aracı")
    subparsers = parser.add_subparsers(dest="mode", help="Çalışma modu")
    
    # Training modu argümanları
    train_parser = subparsers.add_parser("train", help="Eğitim analizi")
    train_parser.add_argument("-p", "--params", type=float, required=True, help="Model parametre sayısı (Milyar)")
    train_parser.add_argument("-t", "--tokens", type=float, required=True, help="Veri kümesi boyutu (Trilyon Token)")
    train_parser.add_argument("-g", "--gpus", type=int, required=True, help="GPU sayısı")
    train_parser.add_argument("--mfu", type=float, default=40.0, help="Model FLOP Verimliliği MFU % (varsayılan: 40.0)")
    train_parser.add_argument("--cost", type=float, default=3.0, help="Saatlik H100 GPU kiralama ücreti USD (varsayılan: 3.0)")
    train_parser.add_argument("--pue", type=float, default=1.3, help="Veri merkezi PUE çarpanı (varsayılan: 1.3)")
    
    # Inference modu argümanları
    infer_parser = subparsers.add_parser("infer", help="Çıkarım analizi")
    infer_parser.add_argument("--preset", type=str, choices=list(MODEL_PRESETS.keys()), default="llama3-70b", help="Hazır model şablonu (varsayılan: llama3-70b)")
    infer_parser.add_argument("-p", "--params", type=float, help="Model parametre sayısı (Milyar, custom seçildiyse zorunlu)")
    infer_parser.add_argument("-l", "--layers", type=int, help="Katman sayısı (custom seçildiyse zorunlu)")
    infer_parser.add_argument("--heads", type=int, help="Attention Heads sayısı (custom seçildiyse zorunlu)")
    infer_parser.add_argument("--kv-heads", type=int, help="Key-Value Heads sayısı (custom seçildiyse zorunlu)")
    infer_parser.add_argument("--head-dim", type=int, default=128, help="Head Dimension (varsayılan: 128)")
    infer_parser.add_argument("--precision", type=str, choices=["FP16", "FP8", "INT8", "INT4"], default="FP8", help="Veri tipi hassasiyeti (varsayılan: FP8)")
    infer_parser.add_argument("-b", "--batch-size", type=int, default=16, help="Batch size (varsayılan: 16)")
    infer_parser.add_argument("-c", "--context-len", type=int, default=4096, help="Context uzunluğu (varsayılan: 4096)")
    
    # Eğer parametre verilmemişse interaktif modu başlat
    if len(sys.argv) == 1:
        interactive_mode()
    else:
        args = parser.parse_args()
        print_banner()
        if args.mode == "train":
            calculate_training(args.params, args.tokens, args.gpus, args.mfu, args.cost, args.pue)
        elif args.mode == "infer":
            if args.preset == "custom":
                if not (args.params and args.layers and args.heads and args.kv_heads):
                    parser.error("Özel (custom) model şablonu için --params, --layers, --heads ve --kv-heads parametreleri zorunludur!")
                params_b = args.params
                layers = args.layers
                heads = args.heads
                kv_heads = args.kv_heads
            else:
                preset = MODEL_PRESETS[args.preset]
                params_b = args.params if args.params else preset["params"]
                layers = args.layers if args.layers else preset["layers"]
                heads = args.heads if args.heads else preset["heads"]
                kv_heads = args.kv_heads if args.kv_heads else preset["kv_heads"]
                
            calculate_inference(args.preset, params_b, layers, heads, kv_heads, args.head_dim, args.precision, args.batch_size, args.context_len, args.batch_size)


if __name__ == "__main__":
    main()
