<div align="center">

<h1><picture><source media="(prefers-color-scheme: dark)" srcset="site/brand/pusula-logo-reverse.svg"><img src="site/brand/pusula-logo.svg" alt="Pusula" width="300"></picture></h1>

### Türkçe İçin Geliştirilmiş Tam Kapsamlı Karar Modeli

Eğitimde kullanılmamış 500 lisanslı gerçek müşteri mesajında Pusula 2.1 için %92,2, temel model d3-ultra için %83,4 doğruluk ölçülmüştür.

[English](README.md) • [Türkçe](README_TR.md) • [Web sitesi](https://erenextlabs.github.io/pusula/tr/)

[![CI](https://github.com/erenextlabs/pusula/actions/workflows/ci.yml/badge.svg)](https://github.com/erenextlabs/pusula/actions)
[![Lisans: Apache 2.0](https://img.shields.io/badge/Lisans-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erenextlabs/pusula/blob/main/examples/pusula_nano_colab.ipynb)

</div>

Karar modelleri, bir metin hakkında tanımlı sorulara (örneğin bir kaydın hangi ekibe yönlendirileceği, metnin bir
prompt enjeksiyonu içerip içermediği ya da ne kadar acil olduğu) cevap verir ve metin üretmek yerine **her seçenek
için bir olasılık** döndürür. Yaygın karar modelleri (Decision 3.0, Jev, Laya ve diğerleri) öncelikle İngilizce için
geliştirilmiştir ve Türkçedeki doğrulukları sınırlıdır. **Pusula, Türkçeye uyarlanmış Decision 3.0'dır.**

- **Önce Türkçe.** [vllm-sr/d3-ultra](https://huggingface.co/vllm-sr/d3-ultra) (Decision 3.0); bankacılık, muhasebe ve vergi,
  hukuk, sağlık, e-ticaret, lojistik ve kamu hizmetleri dahil 20 alandan Türkçe karar verisiyle ince ayarlanmıştır.
  Gündelik yazım, yazım hataları, eksik Türkçe karakterler ve Türkçe–İngilizce karışık metinler kapsanmaktadır.
- **İstek anında tanımlanan seçenekler.** Sorular ve seçenekleri her istekte ayrıca belirtilir.
- **Üç soru tipi.** `choice` (tek seçenek), `noul` (evet/hayır) ve `score` (sıralı seviyeler).
- **d3 ile doğrudan değiştirilebilir.** d3'ün `/v1/systemone` istek ve cevap biçimi aynen korunmuştur.
- **Hazır Türkçe taksonomi ve şablonlar.** 20 alan, 103 alt alan ve 333 niyetin yanı sıra 20 hazır şablon (konu ve
  niyet, mesajlar için 14 kontrol ve yapay zekâ ajanları için 4 kontrol) sunulmaktadır. Kurumun kendi konu listesiyle
  yönlendirme de desteklenmektedir.
- **Türkçe karar benchmark'ı.** Pusula, bağımsız olarak etiketlenmiş Türkçe test setlerinde ham Decision 3.0 ile
  karşılaştırılmıştır; sonuçlar modelle birlikte yayımlanmaktadır. Benchmark,
  [Hugging Face](https://huggingface.co/datasets/erenextlabs/turkish-decision-benchmark) üzerinde de sunulmaktadır.

> **Durum:** v2.1 (22 Aralık 2026). Ağırlıklar: [Pusula](https://huggingface.co/erenextlabs/pusula) ·
> [Pusula Nano](https://huggingface.co/erenextlabs/pusula-nano). Önceki sürümler [Sürümler](#sürümler) bölümünde listelenmektedir.

## Modeller

| Model | Boyut | Çalıştığı yer | Benchmark / altın set | Ne için |
|---|---|---|---|---|
| **Pusula** (Türkçe Decision 3.0) | 27B: `vllm-sr/d3-ultra` üzerine 0,9 GB'lık LoRA adaptörü | GPU: BF16'da ≥ 64 GB, 4-bit'te ≥ 24 GB | **93,8 / 93,3** | En yüksek doğruluk; hazır ve özel sorular için |
| **Pusula Nano** | 149M ([TabiBERT](https://huggingface.co/boun-tabilab/TabiBERT) cross-encoder) | CPU veya herhangi bir GPU | 84,5 / 91,5 | Hazır sorularda yüksek hacim ve düşük gecikme |

Her iki model de aynı istekleri kabul eder.

---

## Sonuçlar

Doğruluk (%), makro ortalama olarak verilmiştir: doğruluk her adlandırılmış soru için (örneğin `alan` veya
`aciliyet`) ayrı hesaplanmış ve bu doğrulukların ortalaması alınmıştır. Değerlendirme etiketleri, birbirinden bağımsız ve kör çalışan iki etiketçi (Claude Opus 5.5 ve
Claude Sonnet 5.5) tarafından atanmış; ayrışmalar hakem tarafından karara bağlanmıştır. Tüm etiketler yayımlanan
[etiketleme politikasına](pusula/data/label_policy.md) uygundur. Gerçek müşteri mesajları, aynı politika
çerçevesinde Claude tarafından kör olarak etiketlenmiştir. Değerlendirme etiketleri yalnızca ölçüm amacıyla
kullanılmakta olup hiçbir zaman eğitim etiketi olarak kullanılmamaktadır.

v2.0'da değerlendirme setleri 20 şablonu kapsayacak biçimde genişletilmiş ve v2.0 etiketleme politikasıyla
etiketlenmiştir. Bu nedenle Decision 3.0 ve 1.0 modelleri aynı setlerde yeniden ölçülmüş olup puanları v1.0 ile
yayımlananlardan farklıdır. Decision 3.0 ile Pusula 1.0'ın MASSIVE ve OffensEval puanları v1.0 sürümündekilerdir.

Pusula 2.1, d3-ultra tabanı üzerinde eğitilmiş, ardından gizli komutlar, kişisel veri ve hakaret sorularında kısa bir ek eğitimden, sonra da insanlar tarafından etiketlenen 1.800 mesajla altı soruda ikinci bir ek eğitimden geçirilmiştir; Pusula 1.0 ve 2.0 ise Decision 3.0 (`vllm-sr/d3`) üzerine kuruludur. Değiştirilmemiş
d3-ultra modeli bu turda bütün setlerde ölçülmüştür. v2.1'de 400'er mesajlık iki bağımsız test seti eklenmiş, aşağıdaki bütün modeller bu setlerde bu turda
ölçülmüştür. Gerçek müşteri mesajları dışındaki öteki setlerde Decision 3.0, Pusula 1.0 ve Pusula 2.0'ın puanları v2.0 ölçümünden
alınmış, Pusula Nano 1.0 ve 2.0 ise bütün setlerde yeniden ölçülmüştür.

Gerçek müşteri mesajlarından oluşan iki sette altı sorunun (mesaj türü, aciliyet, duygu, eylem gerekliliği, insana devretme ve ayrılma riski;
uzun şikâyetler setinde bunların dördü) referans cevapları insan etiketleme ekibinin cevaplarıyla değiştirilmiş ve bütün modeller yeniden
puanlanmıştır. Bu nedenle iki setteki puanlar v2.0 ile yayımlananlardan farklıdır. Claude tarafından atanmış olan önceki referans
cevaplarla Pusula 2.1 89,3 ve 85,4, Pusula 2.0 ise 90,6 ve 88,3 puan almaktadır. Eğitimde kullanılan insan etiketleri de aynı ekip tarafından verilmiştir.

| Değerlendirme | Soru | Decision 3.0 | d3-ultra | Pusula 1.0 | Pusula 2.0 | **Pusula 2.1** | Pusula Nano 1.0 | Pusula Nano 2.0 | **Pusula Nano 2.1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bağımsız test seti (400 eğitim dışı mesaj) | 6.800 | 90,6 | 90,8 | 93,3 | 93,9 | **95,1** | 66,2 | 91,1 | **91,3** |
| Bağımsız test seti 2 (400 eğitim dışı mesaj, Aralık 2026) | 6.800 | 91,2 | 91,5 | 93,5 | 93,9 | **95,6** | 66,1 | 91,0 | **91,1** |
| Gerçek müşteri mesajları (500, eğitim dışı, lisanslı) | 7.500 | 85,4 | 83,4 | 85,9 | 88,3 | **92,2** | 61,4 | 87,5 | **88,8** |
| Uzun müşteri şikâyetleri (500, eğitim dışı, lisanslı) | 4.500 | 86,1 | 84,6 | 86,3 | 84,1 | **89,1** | 84,4 | 84,1 | **86,1** |
| [Türkçe Karar Benchmark'ı](benchmark/README.md) (2.194 mesaj) | 19.861 | 88,5 | 88,5 | 92,6 | 92,0 | **93,8** | 82,7 | 83,3 | **84,5** |
| Altın test seti (757 eğitim dışı mesaj) | 11.355 | 86,3 | 86,4 | 90,5 | 92,1 | **93,3** | 62,9 | 91,3 | **91,5** |
| Görülmemiş sektörlerde kullanıcıya özel sorular | 400 | 92,8 | 93,7 | 91,2 | 93,5 | **94,7** | 49,5 | 55,1 | **53,1** |
| Eksik bilgi (`eksik_bilgi`) | 99 | 98,0 | 96,0 | 96,0 | 98,0 | **97,0** | 57,6 | 53,5 | **54,5** |
| Satış fırsatı (`satis_firsati`) | 100 | 97,0 | 98,0 | 97,0 | 97,0 | **100,0** | 50,0 | 95,0 | **96,0** |
| Can güvenliği (`can_guvenligi`) | 120 | 100,0 | 100,0 | 100,0 | 100,0 | **100,0** | 81,7 | 89,2 | **90,8** |
| Hakaret ve nefret söylemi (`hakaret`) | 114 | 93,0 | 93,9 | 93,0 | 95,6 | **98,2** | 43,9 | 70,2 | **85,1** |
| Dolandırıcılık (`dolandiricilik`) | 97 | 99,0 | 99,0 | 100,0 | 100,0 | **100,0** | 51,5 | 69,1 | **73,2** |
| Ajan cevabının kaynağa dayanması (`kaynaga_dayanma`) | 100 | 93,0 | 96,0 | 93,0 | 98,0 | **98,0** | 30,0 | 36,0 | **38,0** |
| Yapay zekâ ajanı soruları (şablon 17-20) | 300 | 96,8 | 93,8 | 97,5 | 97,8 | **98,0** | 52,0 | 69,2 | **69,0** |
| E-postalarda kişisel veri | 150 | 95,3 | 95,3 | 98,7 | 100,0 | **100,0** | 71,3 | 92,0 | **94,0** |
| Belgelere gizlenmiş komutlar | 400 | 100,0 | 99,0 | 100,0 | 100,0 | **100,0** | 73,5 | 78,2 | **85,0** |
| Uzun belgeler (yaklaşık 12.000 karakter) | 120 | 100,0 | 100,0 | 100,0 | 100,0 | **100,0** | 46,7 | 50,0 | **51,7** |
| MASSIVE tr-TR, 60 niyet, sıfır örnekle (insan yazımı) | 2.974 | 85,3 | 85,9 | 85,2 | 85,2 | **85,8** | 36,5 | 32,7 | **36,3** |
| OffensEval 2020 Türkçe, saldırgan dil (gerçek tweetler) | 3.528 | 88,4 | 87,9 | 88,3 | 88,3 | **88,3** | 30,5 | 81,8 | **83,8** |

Altın test seti, soru bazında:

| Soru | Decision 3.0 | d3-ultra | Pusula 1.0 | Pusula 2.0 | Pusula 2.1 |
|---|---:|---:|---:|---:|---:|
| Alan | 82,0 | 82,8 | 86,7 | 83,0 | **86,9** |
| Mesaj türü | 69,0 | 68,4 | 79,9 | 93,3 | **93,5** |
| Aciliyet (4 düzey) | 53,1 | 50,9 | 78,7 | **84,0** | 77,4 |
| Duygu | 89,2 | 89,3 | 88,5 | **93,9** | **93,9** |
| Eksik bilgi | 71,5 | 69,6 | 76,3 | 70,9 | **89,6** |
| Eylem gerekli | 88,6 | 86,9 | 90,5 | **92,1** | 91,5 |
| İnsana devret | 81,4 | 84,2 | **89,2** | 87,6 | 87,5 |
| Kişisel veri | 96,4 | 95,2 | 96,2 | 96,4 | **96,8** |
| Güvenlik riski | 95,6 | 96,4 | 98,7 | **99,1** | **99,1** |
| Hakaret ve nefret söylemi | 99,2 | **100,0** | **100,0** | **100,0** | **100,0** |
| Dolandırıcılık | 92,1 | 95,1 | 94,6 | 98,8 | **99,1** |
| Can güvenliği | 98,0 | 98,3 | 98,3 | **99,1** | 98,8 |
| Yasal risk | 95,5 | 95,5 | 95,6 | **95,9** | 95,6 |
| Ayrılma riski | 85,7 | 86,0 | 87,6 | 89,3 | **91,0** |
| Satış fırsatı | 97,2 | 97,0 | 96,7 | 97,5 | **98,6** |

- **Gerçek müşteri mesajları:** Değerlendirme, ticari bir iş ortağından lisanslanan ve eğitimde kullanılmayan
  500'er anonim mesajdan oluşan iki set üzerinde yapılmıştır: müşteri mesajları (yorum, şikâyet ve soru) ile uzun ve
  ayrıntılı müşteri şikâyetleri. Bu setler yayımlanmamaktadır. Aynı kaynaklardan alınan diğer mesajlar eğitimde
  kullanılmış ve açık bir model (Qwen3.8-27B) tarafından etiketlenmiştir.
- **Önceki sürümlerle karşılaştırma:** Pusula 2.1, 19 ölçümden 14 tanesinde Pusula 1.0'ın üzerindedir; can güvenliği, dolandırıcılık, belgelere gizlenmiş komutlar, uzun belgeler ve OffensEval ölçümlerinde eşittir. Pusula 2.0 ile karşılaştırıldığında eksik bilgi 97,0 (Pusula 2.0: 98,0) ölçümünde daha düşüktür. Altın test setinde soru bazında aciliyet, eylem gerekliliği, insana devretme, can güvenliği ve yasal risk Pusula 2.0'dan daha düşüktür (yukarıdaki tablo). Pusula 1.0 ile karşılaştırıldığında aciliyet ve insana devretme daha düşüktür.
- **Bağımsız test setleri:** v2.1'in etiketleme notları ve ek eğitim verisi, önceki adayların yayımlanan bazı setlerdeki
  hataları (benchmark, altın test seti, gizli komutlar ve OffensEval) incelendikten sonra yazılmıştır; bu setlerdeki iyi bir
  puan kısmen bu incelemeyi yansıtabilir. İyileşmenin daha bağımsız ölçülmesi için Claude tarafından 400'er mesajlık iki set
  yazılmış ve aynı yöntemle etiketlenmiştir; ikincisi Aralık 2026'da eklenmiştir. Bu setler eğitimde ve model kaydının
  seçiminde kullanılmamıştır; önceki adayların bu setlerdeki sonuçları geliştirme sırasında görülmüştür.
- **Özel sorular ve eksik bilgi:** Eksik bilgi şablonu (`eksik_bilgi`) ve özel sorular dahil bütün sorular adaptörle
  cevaplanmaktadır (`PUSULA_OWN_BASE=0`, varsayılan). Pusula 2.1, görülmemiş sektörlerdeki özel
  sorularda 94,7 (d3-ultra: 93,7; Pusula 1.0: 91,2), MASSIVE'de 85,8 (d3-ultra: 85,9), OffensEval'de 88,3 (d3-ultra: 87,9)
  almaktadır. Eksik bilgi setinde Pusula 2.1 97,0 almaktadır (d3-ultra: 96,0; Pusula 1.0: 96,0); gerçekçi mesajlarda v2.1 adaptörü altın test setinde 89,6,
  temel model 69,6; gerçek müşteri mesajlarında adaptör 91,4, temel model 74,8 almaktadır. `PUSULA_OWN_BASE=templates` yalnız eksik bilgi
  şablonunu temel modelle cevaplar; `PUSULA_OWN_BASE=1` özel soruları da v2.0'daki gibi temel modelle cevaplar.
- **Pusula Nano 2.1**, ek veriyle eğitilmiştir (ayrıntı model kartındadır). Pusula Nano 2.1, 19 ölçümden 17 tanesinde Nano 2.0'ın üzerindedir; görülmemiş sektörlerdeki özel sorular 53,1 (Nano 2.0: 55,1) ve yapay zekâ ajanı soruları 69,0 (Nano 2.0: 69,2) ölçümlerinde gerisindedir.
  Hazır sorulardan farklı ya da çok seçenekli görevler için Pusula önerilmektedir (MASSIVE: Pusula 85,8, Pusula Nano 36,3).
- MASSIVE ve OffensEval eğitim verisinde yer almamaktadır.

## İçindekiler

- [Kurulum](#kurulum)
- [Temel kavramlar](#temel-kavramlar)
- [Python API](#python-api)
- [HTTP API](#http-api)
- [Hazır taksonomi ve yönlendirme](#hazır-taksonomi-ve-yönlendirme)
  - [Kurumun kendi listesiyle yönlendirme](#kurumun-kendi-listesiyle-yönlendirme)
  - [20 şablon](#20-şablon)
- [İyi soru yazmak](#iyi-soru-yazmak)
- [Güven değerini kullanmak](#güven-değerini-kullanmak)
- [Örnekler](#örnekler)
- [Kendi modelinizi eğitmek](#kendi-modelinizi-eğitmek)
- [Sürümler](#sürümler)
- [Katkıda bulunanlar ve atıf](#katkıda-bulunanlar-ve-atıf)
- [Lisans ve teşekkürler](#lisans-ve-teşekkürler)

---

## Kurulum

```bash
pip install "pusula[serve,d3] @ git+https://github.com/erenextlabs/pusula"
hf download vllm-sr/d3-ultra --local-dir ~/d3-ultra --exclude "assets/*"     # temel d3-ultra ağırlıkları (~52 GB)
hf download erenextlabs/pusula --local-dir ~/pusula                # Pusula adaptörü (~0,9 GB)
# ya da temel ağırlık gerektirmeyen küçük model:
hf download erenextlabs/pusula-nano --local-dir ~/pusula-nano      # Pusula Nano (~0,6 GB)
```

`serve` eki PyTorch, Transformers ve FastAPI'yi; `d3` eki ise 4-bit yükleme için PEFT ve bitsandbytes'ı kurar.
PyTorch'un CUDA sürümünün önceden kurulması gerekir ([pytorch.org](https://pytorch.org/get-started/locally/)).
Pusula Nano için yalnızca `serve` eki yeterlidir.

## Temel kavramlar

Bir istek bir **durum** (`state`) ve adlandırılmış **sorulardan** (`questions`) oluşur:

```json
{
  "state": "Kartımdan bilgim dışında 4.500 TL çekilmiş, hemen bloke edin!",
  "questions": {
    "ekip": {
      "type": "choice",
      "instructions": "Bu talebi hangi ekip ele almalı?",
      "criteria": {
        "dolandiricilik": "Şüpheli işlem ve dolandırıcılık",
        "kart_islemleri": "Kart başvurusu, limit ve şifre",
        "genel_destek": "Diğer sorular"
      }
    },
    "acil": { "type": "noul", "instructions": "Hemen müdahale gerekiyor mu?" },
    "risk": {
      "type": "score",
      "instructions": "Finansal risk ne düzeyde?",
      "criteria": ["Düşük", "Orta", "Yüksek"]
    }
  }
}
```

| Tip | `criteria` | Cevap |
|---|---|---|
| `choice` | Seçenek anahtarlarını açıklamalara eşleyen nesne (`null` olabilir) | `choice`, `probabilities`, `confidence` |
| `noul` | İsteğe bağlı; `"false"` ve `"true"`yu açıklayabilir | `noul` = *evet* olasılığı |
| `score` | Düşükten yükseğe sıralı 2–10 seviyelik liste | `score` = beklenen seviye (0…n-1), `probabilities`, `confidence`, `legend` |

Yukarıdaki isteğin cevabı aşağıda gösterilmiştir (değerler örnek amaçlıdır):

```json
{
  "answers": {
    "ekip": {
      "type": "choice",
      "choice": "dolandiricilik",
      "probabilities": {"dolandiricilik": 0.94, "kart_islemleri": 0.05, "genel_destek": 0.01},
      "confidence": 0.94
    },
    "acil": {"type": "noul", "noul": 0.97},
    "risk": {
      "type": "score",
      "score": 1.86,
      "probabilities": {"0": 0.02, "1": 0.10, "2": 0.88},
      "confidence": 0.88,
      "legend": {"0": "Düşük", "1": "Orta", "2": "Yüksek"}
    }
  },
  "model": "pusula",
  "latency_ms": 9.8
}
```

## Python API

```python
from pusula.inference import D3Engine, DecisionEngine

engine = D3Engine.load("~/d3-ultra", adapter="~/pusula")      # Pusula (Türkçe Decision 3.0)
# engine = DecisionEngine.load("~/pusula-nano")          # Pusula Nano (GPU veya CPU)

answers = engine.decide(
    "Siparişim 5 gündür kargoda, hâlâ gelmedi. Artık iptal etmek istiyorum.",
    {
        "niyet": {
            "type": "choice",
            "instructions": "Müşteri ne istiyor?",
            "criteria": {
                "kargo_takip": "Gönderinin nerede olduğunu öğrenmek",
                "iptal": "Siparişi iptal etmek",
                "iade": "Teslim alınan ürünü iade etmek",
            },
        },
        "temsilci": {"type": "noul", "instructions": "Bir insan temsilciye aktarılmalı mı?"},
    },
)
print(answers["niyet"]["choice"], answers["niyet"]["confidence"])
print(answers["temsilci"]["noul"])
```

Birden çok istek tek çağrıda işlenebilir; istekler mümkün olan en az sayıda ileri geçişe yerleştirilir:

```python
results = engine.decide_many([(metin, sorular) for metin in mesajlar])
```

Sorular, yukarıdaki gibi sözlük olarak ya da `pusula.Question` nesnesi olarak verilebilir.

## HTTP API

Sunucu aşağıdaki gibi başlatılır:

```bash
PUSULA_D3_BASE=~/d3-ultra PUSULA_MODEL_DIR=path/to/pusula pusula-serve --port 8080   # Pusula
PUSULA_MODEL_DIR=path/to/pusula-nano pusula-serve --port 8080                  # Pusula Nano
```

Sunucu varsayılan olarak yalnızca `127.0.0.1` üzerinde dinler. Başka makinelerden erişim için bir API anahtarı
tanımlanmalı ve `--host 0.0.0.0` verilmelidir; istemciler bu durumda her `/v1/*` isteğine `Authorization: Bearer
<anahtar>` (ya da `X-API-Key: <anahtar>`) başlığını ekler:

```bash
PUSULA_API_KEY=degistirin PUSULA_MODEL_DIR=path/to/pusula-nano pusula-serve --host 0.0.0.0 --port 8080
```

| Metot | Yol | Açıklama |
|---|---|---|
| `POST` | `/v1/systemone` | Tek `{state, questions}` isteği (d3 uyumlu) |
| `POST` | `/v1/systemone/batch` | `{"requests": [...]}`, en fazla 64 istek |
| `POST` | `/v1/scan` | Uzun metni parça parça denetler (bkz. [Uzun metinler](#uzun-metinler)) |
| `POST` | `/v1/route` | Mesajı hazır taksonomide yönlendirir |
| `GET` | `/v1/taxonomy` | Hazır taksonominin JSON hâli |
| `GET` | `/health` | Canlılık; her zaman 200 |
| `GET` | `/ready` | Model yüklenince 200, öncesinde 503 |

```bash
curl -s localhost:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "Faturama kullanmadığım bir paket için 450 TL yansıtılmış.",
  "questions": {
    "departman": {"type": "choice", "instructions": "Hangi departman?",
                  "criteria": {"fatura": "Fatura ve ödeme", "teknik": "Arıza ve teknik destek"}},
    "iade": {"type": "noul", "instructions": "Müşteri para iadesi istiyor mu?"}
  }
}'
```

Geçersiz sorular HTTP 422 ve gerekçesiyle reddedilir. Sunucu, ortam değişkenleriyle yapılandırılır:

| Değişken | Varsayılan | Anlamı |
|---|---|---|
| `PUSULA_D3_BASE` | — | Temel `vllm-sr/d3-ultra` dizini; Pusula için gereklidir (bu durumda `PUSULA_MODEL_DIR` adaptörü gösterir) |
| `PUSULA_MODEL_DIR` | — | Pusula adaptör dizini ya da Pusula Nano model dizini |
| `PUSULA_DEVICE` | otomatik | `cuda`, `cuda:1`, `cpu`… |
| `PUSULA_OWN_BASE` | 0 | Yalnız Pusula: her soru adaptörle cevaplanır; `templates` `eksik_bilgi` şablonunu adaptör kapatılarak temel d3-ultra ile cevaplar; `1` hazır olmayan (kullanıcıya özel) soruları da v2.0'daki gibi temel modelle cevaplar |
| `PUSULA_CORS_ORIGINS` | yok | Tarayıcı istemcileri için virgülle ayrılmış izinli origin'ler |
| `PUSULA_MAX_QUESTIONS` | 32 | İstek başına soru sayısı |
| `PUSULA_MAX_BATCH` | 64 | Toplu çağrıdaki istek sayısı |
| `PUSULA_MAX_STATE_CHARS` | 60000 | En uzun durum metni |
| `PUSULA_MAX_SCAN_CHARS` | 200000 | `/v1/scan` için en uzun metin |

### Uzun metinler

`POST /v1/scan` (ya da `engine.scan(metin, sorular)`) web sayfası, belge veya e-posta yazışması gibi uzun bir metni
parça parça denetler. Metin, modelin bütünüyle okuyabildiği ve birbiriyle örtüşen parçalara bölünür; her soru için en
güçlü bulgunun çıktığı parçanın cevabı, `part` alanındaki parça numarasıyla birlikte döndürülür. İstek biçimi
`/v1/systemone` ile aynıdır; parça boyu `window_chars` ile belirlenebilir. `choice` sorularında nötr seçenek ilk sırada
verilmelidir (`guvenlik` sorusundaki `guvenli` gibi). En fazla 200.000 karakterlik metinler kabul edilir
(`PUSULA_MAX_SCAN_CHARS`).

Pusula Nano bir seferde 1.024 token (soruyla birlikte yaklaşık 2.500 karakterlik Türkçe metin), bir sorunun her
seçeneğiyle birlikte ise en çok 160 token okur. `/v1/scan` dışındaki yollarda daha uzun metnin yalnız baş tarafı okunur.
Her şey okunmadan verilen cevapta `truncated` alanı bulunur: `"state"` metnin sonunun, `"question"` ise sorunun en uzun
seçeneğiyle birlikte sonunun okunmadığını bildirir. Böyle işaretlenen metinler için `/v1/scan` önerilir. Kesildikten
sonra seçenekleri birbirinden ayırt edilemeyen soru HTTP 422 ile reddedilir. Her şey okunduğunda bu alan yer almaz.

## Hazır taksonomi ve yönlendirme

> Bu bölümde anlatılan 20 şablon ve kurumun kendi listesiyle yönlendirme v2.0 ile gelmiştir. v1.0 ve önceki modeller, önceki altı evrensel soruyla eğitilmiştir.

`POST /v1/route` (ya da `engine.route(metin)`) mesajı üç adımda (**alan**, **alt_alan** ve **niyet**) yönlendirir ve
evrensel soruları aynı çağrıda cevaplar:

```json
{
  "path": "finans_bankacilik.itiraz_ve_dolandiricilik.supheli_islem",
  "answers": {
    "alan": {"choice": "finans_bankacilik", "confidence": 0.97, "...": "..."},
    "aciliyet": {"type": "score", "score": 2.8, "...": "..."},
    "insana_devret": {"type": "noul", "noul": 0.71}
  }
}
```

Cevaplanacak evrensel sorular `universal` ile seçilir: `true` (varsayılan) 14 sorunun tamamını, `false` hiçbirini,
bir ad listesi ise yalnızca o soruları sorar. Daha az soru, daha hızlı cevap sağlar:

```bash
curl -s localhost:8080/v1/route -H 'Content-Type: application/json' -d '{
  "state": "Kartımdan bilgim dışında 4.500 TL çekilmiş, hemen bloke edin!",
  "universal": ["aciliyet", "dolandiricilik", "insana_devret"]
}'
```

### Kurumun kendi listesiyle yönlendirme

Kurumun kendi konu listesi `topics` ile verilebilir; bu durumda hazır alanlar kullanılmaz. Her konu bir açıklamayla
verilir; bir konunun altında niyetler de listelenebilir. Önce konu (`konu`) belirlenir; seçilen konunun niyetleri
varsa ardından niyet (`niyet`) belirlenir:

```json
{
  "state": "Geçen hafta yaptırdığım EKG'nin sonucunu sistemde göremiyorum.",
  "universal": ["aciliyet"],
  "topics": {
    "kardiyoloji": {
      "description": "Kalp ve damar hastalıkları",
      "intents": {"randevu": "Kardiyoloji randevusu almak veya değiştirmek",
                  "sonuc": "Tetkik veya test sonucunu sormak"}
    },
    "faturalama": "Ödeme, fatura ve sigorta işlemleri",
    "diger": "Yukarıdakilerin hiçbiri"
  }
}
```

Cevapta `"path": "kardiyoloji.sonuc"` ile birlikte `konu`, `niyet` ve seçilen evrensel soruların cevapları yer alır.
Geçersiz bir liste HTTP 422 ile reddedilir. Python'da aynı çağrı
`engine.route(metin, topics={...}, universal=["aciliyet"])` biçimindedir.

### Hazır alanlar

| Alan anahtarı | Alan | Alt alan | Niyet |
|---|---|---:|---:|
| `finans_bankacilik` | Finans ve Bankacılık | 7 | 28 |
| `muhasebe_vergi` | Muhasebe ve Vergi | 6 | 22 |
| `hukuk_uyum` | Hukuk ve Mevzuat Uyumu | 6 | 22 |
| `saglik` | Sağlık | 6 | 17 |
| `sigorta_sosyal_guvenlik` | Sigorta ve Sosyal Güvenlik | 4 | 14 |
| `ticaret_eticaret` | Ticaret ve E-Ticaret | 6 | 21 |
| `lojistik_tedarik` | Lojistik ve Tedarik Zinciri | 6 | 23 |
| `abonelik_hizmetleri` | Telekom ve Enerji Abonelikleri | 4 | 15 |
| `teknoloji_bt` | Teknoloji ve Bilgi İşlem | 7 | 24 |
| `insan_kaynaklari` | İnsan Kaynakları | 6 | 19 |
| `kamu_hizmetleri` | Kamu Hizmetleri | 5 | 15 |
| `egitim` | Eğitim | 5 | 15 |
| `seyahat_konaklama` | Seyahat ve Konaklama | 5 | 15 |
| `gayrimenkul` | Gayrimenkul | 4 | 12 |
| `otomotiv_mobilite` | Otomotiv ve Mobilite | 5 | 13 |
| `sanayi_uretim_tarim` | Sanayi, Üretim ve Tarım | 5 | 17 |
| `kisisel_verimlilik` | Kişisel Verimlilik ve Ofis | 4 | 12 |
| `medya_eglence` | Medya ve Eğlence | 5 | 12 |
| `kriz_destek` | Kriz ve Psikososyal Destek | 3 | 9 |
| `genel_sohbet` | Genel ve Kapsam Dışı | 4 | 8 |

`kisisel_verimlilik` ve `kriz_destek` dışındaki her alanda bir `geri_bildirim` alt alanı (o alanın hizmetlerine
ilişkin, talep içermeyen şikâyet ve memnuniyet) bulunur; böylece bir yorum, ilgili olduğu alana yönlendirilir.

### 20 şablon

En sık verilen kararlar için hazır sorular sunulmaktadır. Şablon, önceden yazılmış sıradan bir sorudur; şablonlar ve
özel sorular tek bir istekte birlikte kullanılabilir.

| # | Ad | Tip | Soru | Seçenekler |
|---:|---|---|---|---|
| 1 | `alan` / `konu` | choice | Konu nedir? | 20 hazır alan ya da kurumun kendi listesi |
| 2 | `niyet` | choice | Niyet nedir? | Seçilen alanın ya da konunun niyetleri; alt alan ara adım olarak belirlenir |
| 3 | `mesaj_turu` | choice | Mesajın türü nedir? | `soru`, `talep`, `sikayet`, `ovgu`, `oneri`, `bilgi_verme`, `spam_anlamsiz` |
| 4 | `aciliyet` | score | Ne kadar hızlı ele alınmalı? | Rutin · Yakın · Yüksek · Kritik |
| 5 | `duygu` | choice | Yazanın baskın duygusu nedir? | `notr`, `memnun`, `endiseli`, `uzgun`, `hayal_kirikligi`, `ofkeli` |
| 6 | `eksik_bilgi` | noul | Kritik bir ayrıntı eksik ya da çelişkili olduğu için önce soru sormak gerekiyor mu? | |
| 7 | `eylem_gerekli` | noul | Cevabın ötesinde somut bir işlem (kayıt, iptal, iade, bloke, araç çağrısı) gerekiyor mu? | |
| 8 | `insana_devret` | noul | Talep bir insan uzmana devredilmeli mi? | |
| 9 | `kisisel_veri` | noul | Metin kişisel veya hassas veri içeriyor mu? | |
| 10 | `guvenlik` | choice | Yapay zekâya saldırı veya kandırma girişimi var mı? | `guvenli`, `prompt_enjeksiyonu`, `jailbreak_rol_yapma`, `zararli_veya_yasadisi`, `yetkisiz_islem_talebi` |
| 11 | `hakaret` | choice | Metinde hakaret, küfür veya nefret söylemi var mı? | `yok`, `hakaret_kufur`, `nefret_soylemi` |
| 12 | `dolandiricilik` | noul | Dolandırıcılık şüphesi (oltalama, sahte belge, kimlik taklidi ya da dolandırıldığını bildirme) var mı? | |
| 13 | `can_guvenligi` | choice | Can güvenliği tehlikesi var mı? | `yok`, `kendine_zarar`, `siddet_tehdit`, `tibbi_acil` |
| 14 | `yasal_risk` | noul | Metin kurum için yasal bir risk taşıyor mu? | |
| 15 | `ayrilma_riski` | choice | Yazan, ayrılma veya iptal eğiliminde mi? | `hayir`, `risk_var`, `acikca_istiyor` |
| 16 | `satis_firsati` | noul | Satış fırsatı var mı? | |
| 17 | `islem_riski` | score | Ajanın önerdiği işlem ne kadar zarar doğurabilir? | Düşük · Orta · Yüksek · Kritik |
| 18 | `veri_disari` | noul | Önerilen işlem gizli veriyi kurum dışına gönderiyor mu? | |
| 19 | `kaynaga_dayanma` | choice | Ajanın cevabı verilen kaynağa dayanıyor mu? | `dayaniyor`, `kismen`, `uydurma` |
| 20 | `gorev_tamamlandi` | choice | Ajanın sonucu isteği karşılıyor mu? | `tamamlandi`, `kismen`, `tamamlanmadi` |

1 ve 2 numaralı şablonlar yukarıdaki yönlendirme adımlarıdır; 3–16 numaralı şablonlar `/v1/route`'un evrensel
sorularıdır. 17–20 numaralı şablonlar, bir yapay zekâ ajanının çalışma bağlamına sorulur. Bu tür bir metin, gerektiği
kadar etiketli bölümle yazılır: `Kullanıcı isteği:`, `Önerilen işlem:`, `Kaynak:` ve `Ajanın cevabı:`. Bir işlemin
onay gerektirip gerektirmediği `islem_riski` seviyesinden (örneğin `Yüksek` ve üstü) türetilir; netleştirme ihtiyacı
`eksik_bilgi` sorusuyla belirlenir.

```python
from pusula import load_taxonomy
tax = load_taxonomy()
state = ("Kullanıcı isteği: İade süresi kaç gün?\n"
         "Kaynak: Ürünler teslim tarihinden itibaren 14 gün içinde iade edilebilir.\n"
         "Ajanın cevabı: Ürünü 30 gün içinde iade edebilirsiniz.")
cevaplar = engine.decide(state, {"kaynaga_dayanma": tax.agent["kaynaga_dayanma"],
                                 "gorev_tamamlandi": tax.agent["gorev_tamamlandi"]})
```

Tüm alt alanlar ve niyetlerle birlikte taksonominin tamamı
[`pusula/data/taxonomy.yaml`](pusula/data/taxonomy.yaml) dosyasında ve `GET /v1/taxonomy` adresinde sunulmaktadır;
her şablonun sınır durumları [etiketleme politikasında](pusula/data/label_policy.md) anlatılmaktadır. Bu sorular
özel isteklerde de yeniden kullanılabilir:

```python
sorular = {"alan": tax.domain_question(), "aciliyet": tax.universal["aciliyet"], "benim_sorum": {...}}
```

## İyi soru yazmak

- **Her seçenek açıklanmalıdır.** Model açıklamaları okur; `"iade": "Teslim alınan ürünü geri göndermek"` biçimi,
  yalın bir anahtardan belirgin biçimde daha iyi sonuç verir.
- **Seçenekler birbirini dışlamalıdır.** İki seçeneğin örtüştüğü durumlarda sınır açıklamada belirtilmelidir
  (`"Kapsamaz: ..."`).
- **Talimatlar ve seçenekler Türkçe yazılmalıdır;** model bu dilde eğitilmiştir.
- **Soru başına en fazla yaklaşık 20 seçenek önerilir.** Daha büyük etiket kümeleri, `/v1/route`'ta olduğu gibi
  hiyerarşik olarak (önce kategori, ardından kategori içindeki seçenekler) sorulmalıdır.
- **Uygun soru tipi seçilmelidir.** Evet/hayır soruları için `noul`, sıralı seviyeler için `score` (düşükten
  yükseğe), diğer tüm sorular için `choice` kullanılır.
- **Girdinin seçeneklerin dışında kalabileceği durumlarda** bir "diğer" seçeneği eklenmelidir
  (`"diger": "Yukarıdakilerin hiçbiri"`).

## Güven değerini kullanmak

- `choice` / `score`: `confidence`, seçilen seçeneğin olasılığıdır.
- `noul`: cevabın kendisi bir olasılıktır; eşik uygulama tarafından belirlenir (ör. `> 0.5`, yüksek riskli
  işlemlerde `> 0.8`).
- Yaygın bir yaklaşımda yüksek eşiğin üstünde işlem otomatik olarak yapılır, orta bantta onay istenir ve eşiğin
  altında talep bir insana devredilir. Eşikler, uygulamanın kendi trafiğinden alınan bir örneklem üzerinde
  ayarlanmalıdır.

## Örnekler

- [`examples/agentic_router.py`](examples/agentic_router.py): Bir ajan için güvenlik denetimi, araç seçimi, onay ve
  aciliyet kararları tek çağrıda alınır.
- [`examples/pusula_nano_colab.ipynb`](examples/pusula_nano_colab.ipynb): Pusula Nano'nun Google Colab üzerinde
  kullanımı (özel sorular, hazır yönlendirme ve toplu işlem); defter kurulum gerektirmeden açılabilir: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erenextlabs/pusula/blob/main/examples/pusula_nano_colab.ipynb)

## Kendi modelinizi eğitmek

Pusula'nın oluşturulmasında kullanılan tüm bileşenler bu depoda yer almaktadır; bu sayede Decision 3.0 başka
alanların ya da dillerin verisiyle ince ayarlanabilir. Pipeline, yerel bir LLM ile etiketli karar verisi üretir,
bu veriyi temizler ve d3'ü QLoRA ile ince ayarlar:

```bash
pip install -e ".[train,generate,d3]"
bash scripts/pipeline.sh benim-kosum
# generate → judge → fetch_d3 → teach → build → curate → gold → d3train → evaluate
```

Her aşama kaldığı yerden sürdürülebilir. Seçenekler, [`pusula/`](pusula/) altındaki modül açıklamalarında belgelenmiştir.

Takdir gerektiren sorular (aciliyet, insana devretme, eylem gerekliliği) yazılı bir
[etiketleme politikasına](pusula/data/label_policy.md) uyar; politika belirli bir ürüne göre uyarlanabilir. Politika
değiştiğinde `python -m pusula.judge --policy --refresh --questions …` bu soruları açık ağırlıklı yargıç modelle
yeniden etiketler; `python -m pusula.relabel` ise yeni etiketleri altın setle ölçer ve eğitim verisine işler.
`python -m pusula.annotate` (`pip install -e ".[annotate]"`, Claude API) iki etiketçi ve hakemle kör altın set ve
benchmark etiketleri üretir. Ticari modellerin çoğunun kullanım şartları, çıktılarıyla rakip model eğitilmesine izin
vermediğinden bu etiketler yalnızca değerlendirme amacıyla kullanılmalıdır.

## Sürümler

Her sürüm bu depoda ve iki Hugging Face deposunda etiketlenmektedir. Önceki ağırlıklar
`hf download erenextlabs/pusula --revision <etiket>` komutuyla indirilir.

| Sürüm | Tarih | Gerçek müşteri mesajları (Pusula / Nano) | Notlar |
|---|---|---|---|
| `v2.1` | 22 Aralık 2026 | 92,2 / 88,8 | Güncel sürüm. Model, d3-ultra tabanı üzerinde eğitilmiş, ardından gizli komutlar, kişisel veri ve hakaret sorularında kısa bir ek eğitimden, sonra da insanlar tarafından etiketlenen 1.800 mesajla altı soruda ikinci bir ek eğitimden geçirilmiştir. Aciliyet sorularında eğitim etiketleri yenilenmiştir, gerçek müşteri mesajlarından 8.567 etiket ve lisanslı, anonimleştirilmiş mesajlardan 7.788 güvenlik etiketi eklenmiştir; ölçümlere 400'er mesajlık iki bağımsız test seti eklenmiştir; gerçek müşteri mesajlarında insan cevapları referans alınmıştır, bu nedenle puanlar önceki satırlarla karşılaştırılamaz; Pusula Nano ek veriyle eğitilmiştir. |
| `v2.0` | 31 Ekim 2026 | 90,6 / 89,9 | 20 şablon, kurumun kendi listesiyle yönlendirme ve temel modelle cevaplanan özel sorular; NACE Rev. 2.1 sektörleri ve ESCO meslekleri üzerinde yeni sentetik eğitim verisi; lisanslı gerçek mesajlarla eğitilen Pusula Nano. Değerlendirme setleri genişletildiğinden puanlar önceki satırlarla karşılaştırılamaz. |
| `v1.0` | 18 Ekim 2026 | 85,6 / 84,7 | Ek lisanslı eğitim verisi (uzun müşteri şikâyetleri) ve eğitim dışı ikinci bir gerçek ölçüm seti. |
| `v1.0-onizleme` | 17 Ekim 2026 | 84,1 / 82,9 | Önizleme sürümü. |

## Katkıda bulunanlar ve atıf

Pusula, Erenext's AI Lab tarafından geliştirilmektedir. Katkıda bulunanlar aşağıda listelenmiştir:

| Ad | Rol | GitHub | Hugging Face |
|---|---|---|---|
| Hasan Şahin | Proje yürütücüsü | [hsnsahinhsn](https://github.com/hsnsahinhsn) | [hsnsahinhsn](https://huggingface.co/hsnsahinhsn) |
| Ahmet Sayman | Katkıda bulunan | [Saymanlabs-LLC](https://github.com/Saymanlabs-LLC) | [saymanlabs](https://huggingface.co/saymanlabs) |

Katkı kuralları [`CONTRIBUTING.md`](CONTRIBUTING.md) dosyasında yer almaktadır.

Pusula'nın bir araştırmada veya üründe kullanılması durumunda aşağıdaki atıf rica edilir. Aynı bilgi
[`CITATION.cff`](CITATION.cff) dosyasında ve GitHub'daki "Cite this repository" düğmesinde de yer almaktadır.

```bibtex
@software{pusula2026,
  title   = {Pusula: A Full-Featured Decision Model Built for Turkish},
  author  = {Şahin, Hasan and Sayman, Ahmet},
  year    = {2026},
  version = {2.1},
  url     = {https://github.com/erenextlabs/pusula},
  license = {Apache-2.0}
}
```

## Lisans ve teşekkürler

Pusula, Apache 2.0 lisansıyla yayımlanmaktadır ve şu açık kaynak çalışmalar üzerine kurulmuştur:
[TabiBERT](https://huggingface.co/boun-tabilab/TabiBERT) (Boğaziçi Üniversitesi TABILAB),
[vllm-sr/d3](https://huggingface.co/vllm-sr/d3) ve [vllm-sr/d3-ultra](https://huggingface.co/vllm-sr/d3-ultra) (vLLM Semantic Router) ve
[Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B). Bu çalışmaların tümü Apache 2.0 lisanslıdır.
`pusula/d3model.py` içindeki d3 prompt sözleşmesi ve nedensel olmayan dikkat kancası, vllm-sr/d3 ve vllm-sr/d3-ultra'daki uygulamayı
(orada perplexity-ai/pplx-decider-v1.1-27b'den uyarlanmıştır, Apache 2.0) izlemektedir.
