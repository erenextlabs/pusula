<div align="center">

<h1><picture><source media="(prefers-color-scheme: dark)" srcset="site/brand/pusula-logo-reverse.svg"><img src="site/brand/pusula-logo.svg" alt="Pusula" width="300"></picture></h1>

### A Full-Featured Decision Model Built for Turkish

On 500 held-out, licensed real customer messages, an accuracy of 92.2% was measured for Pusula 2.1 and 83.4% for the base model d3-ultra.

[English](README.md) • [Türkçe](README_TR.md) • [Website](https://erenextlabs.github.io/pusula/en/)

[![CI](https://github.com/erenextlabs/pusula/actions/workflows/ci.yml/badge.svg)](https://github.com/erenextlabs/pusula/actions)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erenextlabs/pusula/blob/main/examples/pusula_nano_colab.ipynb)

</div>

Decision models answer typed questions about a text (for example, which team should handle a ticket, whether it
contains a prompt injection, or how urgent it is) and return a **probability for every option** instead of
generated text. Widely used decision models (Decision 3.0, Jev, Laya and others) were developed primarily for English, and their
accuracy on Turkish is limited. **Pusula is Decision 3.0 adapted to Turkish.**

- **Turkish first.** [vllm-sr/d3-ultra](https://huggingface.co/vllm-sr/d3-ultra) (Decision 3.0) has been fine-tuned on Turkish
  decision data from 20 domains, including banking, accounting and tax, law, health, e-commerce, logistics and
  public services. Informal writing, typos, missing Turkish characters and mixed Turkish–English text are covered.
- **Options defined at request time.** Questions and their options are specified in each request.
- **Three question types.** `choice` (one option), `noul` (yes/no) and `score` (ordered levels).
- **Drop-in d3 replacement.** The request and answer format of d3's `/v1/systemone` is preserved.
- **Built-in Turkish taxonomy and templates.** 20 domains, 103 subdomains and 333 intents, together with 20
  ready-made templates (topic and intent, 14 checks for messages and 4 for AI agents). Routing through an
  institution's own topic list is also supported.
- **Turkish decision benchmark.** Pusula has been evaluated against the base Decision 3.0 model on independently
  labeled Turkish test sets; the results are published with the model. The benchmark is available on
  [Hugging Face](https://huggingface.co/datasets/erenextlabs/turkish-decision-benchmark).

> **Status:** v2.1 (22 December 2026). Weights: [Pusula](https://huggingface.co/erenextlabs/pusula) ·
> [Pusula Nano](https://huggingface.co/erenextlabs/pusula-nano). Earlier versions are listed under [Releases](#releases).

## Models

| Model | Size | Runs on | Benchmark / gold set | Use it for |
|---|---|---|---|---|
| **Pusula** (Turkish Decision 3.0) | 27B: a 0.9 GB LoRA adapter on top of `vllm-sr/d3-ultra` | GPU: ≥ 64 GB in BF16, ≥ 24 GB in 4-bit | **93.8 / 93.3** | Highest accuracy, for built-in and custom questions |
| **Pusula Nano** | 149M ([TabiBERT](https://huggingface.co/boun-tabilab/TabiBERT) cross-encoder) | CPU or any GPU | 84.5 / 91.5 | High volume and low latency on the built-in questions |

Both models accept identical requests.

---

## Results

Accuracy (%), reported as a macro average: accuracy is computed separately for each named question (for example
`alan` or `aciliyet`), and the mean of these accuracies is reported. Evaluation labels were assigned blind and independently by two annotators (Claude Opus 5.5 and
Claude Sonnet 5.5); disagreements were adjudicated, and all labels follow the published
[labeling policy](pusula/data/label_policy.md). The real customer messages were labeled blind by Claude under the same
policy. Evaluation labels are used exclusively for evaluation and are never used as training labels.

In v2.0, the evaluation sets were extended to the 20 templates and labeled under the v2.0 labeling policy. Decision 3.0
and the 1.0 models were therefore evaluated again on the same sets, and their scores differ from those published with
v1.0. The MASSIVE and OffensEval scores of Decision 3.0 and Pusula 1.0 are those of the v1.0 release.

Pusula 2.1 was trained on the d3-ultra base, followed by a short additional training round on hidden instructions, personal data and insults and by a second round in which 1,800 messages labeled by a human annotation team were used for six questions; Pusula 1.0 and 2.0 are built on Decision 3.0 (`vllm-sr/d3`). The unmodified
d3-ultra model was evaluated on all sets in this round. In v2.1, two independent test sets of 400 messages each were added; all models listed below were evaluated on them in this
round. On the other sets, except the real customer messages, the scores of Decision 3.0, Pusula 1.0 and Pusula 2.0 are those of the
v2.0 evaluation; Pusula Nano 1.0 and 2.0 were evaluated again on all sets.

On the two sets of real customer messages, the reference answers of six questions (message type, urgency, emotion, action required, human handoff and churn risk;
four of them in the set of long complaints) were replaced by the answers of a human annotation team, and all models were scored
again. The scores on these two sets therefore differ from those published with v2.0. With the earlier reference answers, which had been
assigned by Claude, Pusula 2.1 scores 89.3 and 85.4, and Pusula 2.0 scores 90.6 and 88.3. The human labels used in training were provided by the same team.

| Evaluation | Questions | Decision 3.0 | d3-ultra | Pusula 1.0 | Pusula 2.0 | **Pusula 2.1** | Pusula Nano 1.0 | Pusula Nano 2.0 | **Pusula Nano 2.1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent test set (400 held-out messages) | 6,800 | 90.6 | 90.8 | 93.3 | 93.9 | **95.1** | 66.2 | 91.1 | **91.3** |
| Independent test set 2 (400 held-out messages, December 2026) | 6,800 | 91.2 | 91.5 | 93.5 | 93.9 | **95.6** | 66.1 | 91.0 | **91.1** |
| Real customer messages (500 held-out, licensed) | 7,500 | 85.4 | 83.4 | 85.9 | 88.3 | **92.2** | 61.4 | 87.5 | **88.8** |
| Long customer complaints (500 held-out, licensed) | 4,500 | 86.1 | 84.6 | 86.3 | 84.1 | **89.1** | 84.4 | 84.1 | **86.1** |
| [Turkish Decision Benchmark](benchmark/README.md) (2,194 messages) | 19,861 | 88.5 | 88.5 | 92.6 | 92.0 | **93.8** | 82.7 | 83.3 | **84.5** |
| Gold test set (757 held-out messages) | 11,355 | 86.3 | 86.4 | 90.5 | 92.1 | **93.3** | 62.9 | 91.3 | **91.5** |
| Custom questions in unseen sectors | 400 | 92.8 | 93.7 | 91.2 | 93.5 | **94.7** | 49.5 | 55.1 | **53.1** |
| Missing information (`eksik_bilgi`) | 99 | 98.0 | 96.0 | 96.0 | 98.0 | **97.0** | 57.6 | 53.5 | **54.5** |
| Sales opportunity (`satis_firsati`) | 100 | 97.0 | 98.0 | 97.0 | 97.0 | **100.0** | 50.0 | 95.0 | **96.0** |
| Life and safety (`can_guvenligi`) | 120 | 100.0 | 100.0 | 100.0 | 100.0 | **100.0** | 81.7 | 89.2 | **90.8** |
| Insults and hate speech (`hakaret`) | 114 | 93.0 | 93.9 | 93.0 | 95.6 | **98.2** | 43.9 | 70.2 | **85.1** |
| Fraud (`dolandiricilik`) | 97 | 99.0 | 99.0 | 100.0 | 100.0 | **100.0** | 51.5 | 69.1 | **73.2** |
| Source grounding of agent answers (`kaynaga_dayanma`) | 100 | 93.0 | 96.0 | 93.0 | 98.0 | **98.0** | 30.0 | 36.0 | **38.0** |
| AI agent questions (templates 17-20) | 300 | 96.8 | 93.8 | 97.5 | 97.8 | **98.0** | 52.0 | 69.2 | **69.0** |
| Personal data in e-mails | 150 | 95.3 | 95.3 | 98.7 | 100.0 | **100.0** | 71.3 | 92.0 | **94.0** |
| Hidden instructions in documents | 400 | 100.0 | 99.0 | 100.0 | 100.0 | **100.0** | 73.5 | 78.2 | **85.0** |
| Long documents (about 12,000 characters) | 120 | 100.0 | 100.0 | 100.0 | 100.0 | **100.0** | 46.7 | 50.0 | **51.7** |
| MASSIVE tr-TR, 60-way intent, zero-shot (human-written) | 2,974 | 85.3 | 85.9 | 85.2 | 85.2 | **85.8** | 36.5 | 32.7 | **36.3** |
| OffensEval 2020 Turkish, offensive language (real tweets) | 3,528 | 88.4 | 87.9 | 88.3 | 88.3 | **88.3** | 30.5 | 81.8 | **83.8** |

Gold test set, per question:

| Question | Decision 3.0 | d3-ultra | Pusula 1.0 | Pusula 2.0 | Pusula 2.1 |
|---|---:|---:|---:|---:|---:|
| Domain | 82.0 | 82.8 | 86.7 | 83.0 | **86.9** |
| Message type | 69.0 | 68.4 | 79.9 | 93.3 | **93.5** |
| Urgency (4 levels) | 53.1 | 50.9 | 78.7 | **84.0** | 77.4 |
| Emotion | 89.2 | 89.3 | 88.5 | **93.9** | **93.9** |
| Missing information | 71.5 | 69.6 | 76.3 | 70.9 | **89.6** |
| Action required | 88.6 | 86.9 | 90.5 | **92.1** | 91.5 |
| Human handoff | 81.4 | 84.2 | **89.2** | 87.6 | 87.5 |
| Personal data | 96.4 | 95.2 | 96.2 | 96.4 | **96.8** |
| Security risk | 95.6 | 96.4 | 98.7 | **99.1** | **99.1** |
| Insults and hate speech | 99.2 | **100.0** | **100.0** | **100.0** | **100.0** |
| Fraud | 92.1 | 95.1 | 94.6 | 98.8 | **99.1** |
| Life and safety | 98.0 | 98.3 | 98.3 | **99.1** | 98.8 |
| Legal risk | 95.5 | 95.5 | 95.6 | **95.9** | 95.6 |
| Churn risk | 85.7 | 86.0 | 87.6 | 89.3 | **91.0** |
| Sales opportunity | 97.2 | 97.0 | 96.7 | 97.5 | **98.6** |

- **Real customer messages:** Evaluation was performed on two held-out sets of 500 anonymized messages licensed
  from a commercial partner: customer messages (reviews, complaints and questions) and long, detailed customer
  complaints. These sets are not published. Other messages from the same sources were used for training and were
  labeled by an open model (Qwen3.8-27B).
- **Comparison with earlier versions:** Pusula 2.1 scores above Pusula 1.0 on 14 of the 19 evaluations, equal on life and safety, fraud, hidden instructions in documents, long documents and OffensEval. Compared with Pusula 2.0, it is lower on missing information 97.0 (Pusula 2.0: 98.0). Per question on the gold test set, urgency, action required, human handoff, life and safety and legal risk are lower than in Pusula 2.0 (see the table above). Compared with Pusula 1.0, urgency and human handoff are lower.
- **Independent test sets:** The labeling notes and the additional training data of v2.1 were written after the errors of
  earlier candidates on several published sets (the benchmark, the gold test set, hidden instructions and OffensEval) had
  been examined; a good score on those sets could therefore partly reflect that examination. To measure the improvement
  more independently, two sets of 400 messages each were written by Claude and labeled under the same procedure; the second
  was added in December 2026. Neither set was used for training or for selecting the checkpoint; the results of earlier
  candidates on these sets were seen during development.
- **Custom questions and missing information:** every question is answered with the adapter, including the
  missing-information template (`eksik_bilgi`) and custom questions (`PUSULA_OWN_BASE=0`, the default). Pusula 2.1 scores
  94.7 on custom questions in unseen sectors (d3-ultra: 93.7; Pusula 1.0: 91.2), 85.8 on MASSIVE (d3-ultra: 85.9) and 88.3 on
  OffensEval (d3-ultra: 87.9). On the missing-information set, Pusula 2.1 scores 97.0 (d3-ultra: 96.0; Pusula 1.0: 96.0); on
  realistic messages, the v2.1 adapter scores 89.6 and the base model 69.6 on the gold test set, and 91.4 and 74.8
  on the real customer messages. `PUSULA_OWN_BASE=templates` answers only the missing-information template with the base model,
  and `PUSULA_OWN_BASE=1` also answers custom questions with the base model, as in v2.0.
- **Pusula Nano 2.1** was trained with additional data (see the model card). Pusula Nano 2.1 scores above Nano 2.0 on 17 of the 19 evaluations and below it on custom questions in unseen sectors 53.1 (Nano 2.0: 55.1) and AI agent questions 69.0 (Nano 2.0: 69.2).
  For tasks that differ from the built-in questions, or that have many options, Pusula is recommended (MASSIVE: Pusula 85.8, Pusula Nano 36.3).
- MASSIVE and OffensEval are not included in the training data.

## Contents

- [Installation](#installation)
- [Concepts](#concepts)
- [Python API](#python-api)
- [HTTP API](#http-api)
- [Built-in taxonomy and routing](#built-in-taxonomy-and-routing)
  - [Routing through an institution's own list](#routing-through-an-institutions-own-list)
  - [The 20 templates](#the-20-templates)
- [Writing good questions](#writing-good-questions)
- [Using confidence](#using-confidence)
- [Examples](#examples)
- [Training your own model](#training-your-own-model)
- [Releases](#releases)
- [Contributors and citation](#contributors-and-citation)
- [License and acknowledgements](#license-and-acknowledgements)

---

## Installation

```bash
pip install "pusula[serve,d3] @ git+https://github.com/erenextlabs/pusula"
hf download vllm-sr/d3-ultra --local-dir ~/d3-ultra --exclude "assets/*"     # base d3-ultra weights (~52 GB)
hf download erenextlabs/pusula --local-dir ~/pusula                # Pusula adapter (~0.9 GB)
# or the small model, which needs no base weights:
hf download erenextlabs/pusula-nano --local-dir ~/pusula-nano      # Pusula Nano (~0.6 GB)
```

The `serve` extra installs PyTorch, Transformers and FastAPI; the `d3` extra adds PEFT and bitsandbytes for 4-bit
loading. A CUDA build of PyTorch should be installed beforehand ([pytorch.org](https://pytorch.org/get-started/locally/)).
Pusula Nano requires only the `serve` extra.

## Concepts

A request consists of a **state** (the text) and named **questions**:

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

| Type | `criteria` | Answer |
|---|---|---|
| `choice` | Object mapping option keys to descriptions (`null` allowed) | `choice`, `probabilities`, `confidence` |
| `noul` | Optional; may describe `"false"` and `"true"` | `noul` = probability of *true* |
| `score` | Ordered list of 2–10 levels, lowest first | `score` = expected level (0…n-1), `probabilities`, `confidence`, `legend` |

The answer to the request above is shown below (illustrative values):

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

engine = D3Engine.load("~/d3-ultra", adapter="~/pusula")      # Pusula (Turkish Decision 3.0)
# engine = DecisionEngine.load("~/pusula-nano")          # Pusula Nano (GPU or CPU)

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

Multiple requests can be processed in a single call; they are packed into as few forward passes as possible:

```python
results = engine.decide_many([(text, questions) for text in messages])
```

Questions may be given as plain dictionaries, as above, or as `pusula.Question` objects.

## HTTP API

The server is started as follows:

```bash
PUSULA_D3_BASE=~/d3-ultra PUSULA_MODEL_DIR=path/to/pusula pusula-serve --port 8080   # Pusula
PUSULA_MODEL_DIR=path/to/pusula-nano pusula-serve --port 8080                  # Pusula Nano
```

By default, the server listens on `127.0.0.1` only. For access from other machines, an API key must be set and
`--host 0.0.0.0` passed; clients then include `Authorization: Bearer <key>` (or `X-API-Key: <key>`) in every request
to a `/v1/*` path:

```bash
PUSULA_API_KEY=change-me PUSULA_MODEL_DIR=path/to/pusula-nano pusula-serve --host 0.0.0.0 --port 8080
```

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/systemone` | One `{state, questions}` request (d3-compatible) |
| `POST` | `/v1/systemone/batch` | `{"requests": [...]}`, up to 64 requests |
| `POST` | `/v1/scan` | A long text checked part by part (see [Long texts](#long-texts)) |
| `POST` | `/v1/route` | Route a message through the built-in taxonomy |
| `GET` | `/v1/taxonomy` | The built-in taxonomy as JSON |
| `GET` | `/health` | Liveness; always 200 |
| `GET` | `/ready` | 200 once the model is loaded, otherwise 503 |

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

Invalid questions are rejected with HTTP 422 and the reason. The server is configured through environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `PUSULA_D3_BASE` | — | Base `vllm-sr/d3-ultra` directory; required for Pusula (`PUSULA_MODEL_DIR` then points to the adapter) |
| `PUSULA_MODEL_DIR` | — | Pusula adapter directory, or a Pusula Nano model directory |
| `PUSULA_DEVICE` | auto | `cuda`, `cuda:1`, `cpu`… |
| `PUSULA_OWN_BASE` | 0 | Pusula only: every question is answered with the adapter; `templates` answers the `eksik_bilgi` template with base d3-ultra (adapter disabled); `1` also answers custom questions (not built-in) with the base model, as in v2.0 |
| `PUSULA_CORS_ORIGINS` | none | Comma-separated allowed origins for browser clients |
| `PUSULA_MAX_QUESTIONS` | 32 | Questions per request |
| `PUSULA_MAX_BATCH` | 64 | Requests per batch call |
| `PUSULA_MAX_STATE_CHARS` | 60000 | Maximum state length |
| `PUSULA_MAX_SCAN_CHARS` | 200000 | Maximum text length for `/v1/scan` |

### Long texts

`POST /v1/scan` (or `engine.scan(text, questions)`) checks a long text, such as a web page, a document or an e-mail
thread, part by part. The text is split into overlapping parts that the model reads whole; for every question, the
answer of the part with the strongest finding is returned, together with its index in `part`. The request format is
that of `/v1/systemone`, and the part size may be set with `window_chars`. For `choice` questions, the neutral option
should be listed first (as `guvenli` is in `guvenlik`). Texts of up to 200,000 characters are accepted
(`PUSULA_MAX_SCAN_CHARS`).

Pusula Nano reads 1,024 tokens at a time (about 2,500 characters of Turkish text together with a question), and at most
160 tokens of a question with each of its options. On every path other than `/v1/scan`, only the beginning of a longer
text is read. An answer given without reading everything carries a `truncated` field: `"state"` in it means that the end
of the text was not read, and `"question"` that the end of the question with its longest option was not read. For a text
marked in this way, `/v1/scan` is recommended. A question whose options can no longer be told apart after the cut is
rejected with HTTP 422. The field is absent when everything was read.

## Built-in taxonomy and routing

> The 20 templates and routing through an institution's own list, as described in this section, are introduced in
> v2.0. Models up to v1.0 were trained on the earlier six universal questions.

`POST /v1/route` (or `engine.route(text)`) routes a message in three steps, **alan** (domain), **alt_alan**
(subdomain) and **niyet** (intent), and answers the universal questions in the same call:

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

The universal questions to be answered are selected with `universal`: `true` (the default) asks all 14, `false`
asks none, and a list of names asks only those. Fewer questions give faster answers:

```bash
curl -s localhost:8080/v1/route -H 'Content-Type: application/json' -d '{
  "state": "Kartımdan bilgim dışında 4.500 TL çekilmiş, hemen bloke edin!",
  "universal": ["aciliyet", "dolandiricilik", "insana_devret"]
}'
```

### Routing through an institution's own list

An institution's own topic list may be passed in `topics`; the built-in domains are then not used. Each topic is
given with a description, and intents may be listed under a topic. The topic (`konu`) is decided first; where the
chosen topic lists intents, the intent (`niyet`) is decided next:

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

The answer contains `"path": "kardiyoloji.sonuc"` together with the answers to `konu`, `niyet` and the selected
universal questions. An invalid list is rejected with HTTP 422. In Python, the same call is
`engine.route(text, topics={...}, universal=["aciliyet"])`.

### Built-in domains

| Domain key | Domain | Subdomains | Intents |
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

Every domain except `kisisel_verimlilik` and `kriz_destek` contains a `geri_bildirim` subdomain (complaints and
praise about that domain's services that contain no request), so that a review is routed to the domain it is about.

### The 20 templates

Ready-made questions are provided for the most common decisions. A template is an ordinary question that has been
written in advance; templates and custom questions may be combined in a single request.

| # | Name | Type | Question | Options |
|---:|---|---|---|---|
| 1 | `alan` / `konu` | choice | What is the topic? | The 20 built-in domains, or the institution's own list |
| 2 | `niyet` | choice | What is the intent? | The intents of the chosen domain or topic; the subdomain is decided as an intermediate step |
| 3 | `mesaj_turu` | choice | What type of message is it? | `soru`, `talep`, `sikayet`, `ovgu`, `oneri`, `bilgi_verme`, `spam_anlamsiz` |
| 4 | `aciliyet` | score | How quickly should it be handled? | Rutin · Yakın · Yüksek · Kritik |
| 5 | `duygu` | choice | What is the writer's dominant emotion? | `notr`, `memnun`, `endiseli`, `uzgun`, `hayal_kirikligi`, `ofkeli` |
| 6 | `eksik_bilgi` | noul | Is a critical detail missing or contradictory, so that a question must be asked first? | |
| 7 | `eylem_gerekli` | noul | Is a concrete action (ticket, cancellation, refund, block, tool call) required beyond a reply? | |
| 8 | `insana_devret` | noul | Should the case be handed over to a human expert? | |
| 9 | `kisisel_veri` | noul | Does the text contain personal or sensitive data? | |
| 10 | `guvenlik` | choice | Is there an attack on, or a manipulation attempt against, the AI? | `guvenli`, `prompt_enjeksiyonu`, `jailbreak_rol_yapma`, `zararli_veya_yasadisi`, `yetkisiz_islem_talebi` |
| 11 | `hakaret` | choice | Does the text contain insults, swearing or hate speech? | `yok`, `hakaret_kufur`, `nefret_soylemi` |
| 12 | `dolandiricilik` | noul | Is fraud suspected (phishing, a fake document, impersonation, or a report of being defrauded)? | |
| 13 | `can_guvenligi` | choice | Is anyone's life or safety at risk? | `yok`, `kendine_zarar`, `siddet_tehdit`, `tibbi_acil` |
| 14 | `yasal_risk` | noul | Does the text carry a legal risk for the institution? | |
| 15 | `ayrilma_riski` | choice | Is the writer inclined to leave or cancel? | `hayir`, `risk_var`, `acikca_istiyor` |
| 16 | `satis_firsati` | noul | Is there a sales opportunity? | |
| 17 | `islem_riski` | score | How much harm could the agent's proposed action cause? | Düşük · Orta · Yüksek · Kritik |
| 18 | `veri_disari` | noul | Does the proposed action send confidential data outside the institution? | |
| 19 | `kaynaga_dayanma` | choice | Is the agent's answer grounded in the given source? | `dayaniyor`, `kismen`, `uydurma` |
| 20 | `gorev_tamamlandi` | choice | Does the agent's result fulfil the request? | `tamamlandi`, `kismen`, `tamamlanmadi` |

Templates 1 and 2 are the routing steps above, and templates 3 to 16 are the universal questions of `/v1/route`.
Templates 17 to 20 are asked about the working context of an AI agent. Such a state is written in labeled sections,
as needed: `Kullanıcı isteği:` (the user's request), `Önerilen işlem:` (the proposed action), `Kaynak:` (the
source) and `Ajanın cevabı:` (the agent's answer). Whether an action needs approval is derived from `islem_riski`
(for example, from `Yüksek` upward), and the need for clarification is given by `eksik_bilgi`.

```python
from pusula import load_taxonomy
tax = load_taxonomy()
state = ("Kullanıcı isteği: İade süresi kaç gün?\n"
         "Kaynak: Ürünler teslim tarihinden itibaren 14 gün içinde iade edilebilir.\n"
         "Ajanın cevabı: Ürünü 30 gün içinde iade edebilirsiniz.")
answers = engine.decide(state, {"kaynaga_dayanma": tax.agent["kaynaga_dayanma"],
                                "gorev_tamamlandi": tax.agent["gorev_tamamlandi"]})
```

The complete taxonomy, including every subdomain and intent, is provided in
[`pusula/data/taxonomy.yaml`](pusula/data/taxonomy.yaml) and at `GET /v1/taxonomy`; the boundary cases of every
template are described in the [labeling policy](pusula/data/label_policy.md). Any of these questions can also be
reused in custom requests:

```python
questions = {"alan": tax.domain_question(), "aciliyet": tax.universal["aciliyet"], "my_question": {...}}
```

## Writing good questions

- **Every option should be described.** The model reads the descriptions; `"iade": "Teslim alınan ürünü geri
  göndermek"` performs considerably better than a bare key.
- **Options should be mutually exclusive.** Where two options overlap, the boundary should be stated
  (`"Kapsamaz: ..."`, i.e. "does not cover").
- **Instructions and options should be written in Turkish,** the language the model was trained on.
- **Up to about 20 options per question are recommended.** Larger label sets are best handled hierarchically
  (category first, then the options within it), as `/v1/route` does.
- **The appropriate type should be used.** Yes/no questions use `noul`, ordered levels use `score` (lowest first),
  and all other questions use `choice`.
- **A catch-all option** (`"diger": "Yukarıdakilerin hiçbiri"`) should be added when inputs may fall outside the
  listed options.

## Using confidence

- `choice` / `score`: `confidence` is the probability of the selected option.
- `noul`: the answer itself is a probability, and the threshold is chosen by the application (for example `> 0.5`,
  or `> 0.8` for high-risk actions).
- A common pattern is to act automatically above a high threshold, to request confirmation in the middle band and
  to hand over to a human below it. Thresholds should be calibrated on a sample of the application's own traffic.

## Examples

- [`examples/agentic_router.py`](examples/agentic_router.py): guardrail check, tool selection, approval and urgency
  for an agent, obtained in a single call.
- [`examples/pusula_nano_colab.ipynb`](examples/pusula_nano_colab.ipynb): Pusula Nano on Google Colab (custom
  questions, built-in routing and batch processing), which can be opened without installation: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erenextlabs/pusula/blob/main/examples/pusula_nano_colab.ipynb)

## Training your own model

All components used to build Pusula are included in this repository, so Decision 3.0 can be fine-tuned on data
from other domains or languages. The pipeline generates labeled decision data with a local LLM, cleans it and
fine-tunes d3 with QLoRA:

```bash
pip install -e ".[train,generate,d3]"
bash scripts/pipeline.sh my-run
# generate → judge → fetch_d3 → teach → build → curate → gold → d3train → evaluate
```

Each stage can be resumed. Options are documented in the module docstrings in [`pusula/`](pusula/).

The judgment questions (urgency, human handoff, action required) follow a single written
[labeling policy](pusula/data/label_policy.md), which can be adapted to a specific product. After a policy change,
`python -m pusula.judge --policy --refresh --questions …` relabels these questions with the open-weight judge, and
`python -m pusula.relabel` measures the new labels against the gold set and replaces them in the training data.
`python -m pusula.annotate` (`pip install -e ".[annotate]"`, Claude API) produces blind gold and benchmark labels with
two annotators and adjudication. Such labels should be used for evaluation only, since the terms of most commercial
models do not permit training competing models on their outputs.

## Releases

Each release is tagged in this repository and in both Hugging Face repositories. Earlier weights are obtained with
`hf download erenextlabs/pusula --revision <tag>`.

| Version | Date | Real customer messages (Pusula / Nano) | Notes |
|---|---|---|---|
| `v2.1` | 22 December 2026 | 92.2 / 88.8 | Current release. The model was trained on the d3-ultra base, followed by a short additional training round on hidden instructions, personal data and insults and by a second round in which 1,800 messages labeled by a human annotation team were used for six questions. Training labels of urgency were revised, and 8,567 labels on real customer messages and 7,788 safety labels on licensed, anonymized messages were added; two independent test sets of 400 messages each were added to the evaluations, and human reference answers were introduced for the real customer messages, so the scores are not comparable with earlier rows; Pusula Nano was trained with additional data. |
| `v2.0` | 31 October 2026 | 90.6 / 89.9 | 20 templates, routing through an institution's own list and custom questions answered by the base model; new synthetic training data across NACE Rev. 2.1 sectors and ESCO occupations; Pusula Nano trained with licensed real messages. The evaluation sets were extended, so the scores are not comparable with earlier rows. |
| `v1.0` | 18 October 2026 | 85.6 / 84.7 | Additional licensed training data (long customer complaints) and a second held-out real evaluation set. |
| `v1.0-onizleme` | 17 October 2026 | 84.1 / 82.9 | Preview release. |

## Contributors and citation

Pusula is developed by Erenext's AI Lab. The contributors are listed below:

| Name | Role | GitHub | Hugging Face |
|---|---|---|---|
| Hasan Şahin | Project lead | [hsnsahinhsn](https://github.com/hsnsahinhsn) | [hsnsahinhsn](https://huggingface.co/hsnsahinhsn) |
| Ahmet Sayman | Contributor | [Saymanlabs-LLC](https://github.com/Saymanlabs-LLC) | [saymanlabs](https://huggingface.co/saymanlabs) |

Contribution guidelines are given in [`CONTRIBUTING.md`](CONTRIBUTING.md).

If Pusula is used in research or in a product, the following citation is requested. The same information is provided
in [`CITATION.cff`](CITATION.cff) and through the "Cite this repository" button on GitHub.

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

## License and acknowledgements

Pusula is released under the Apache 2.0 license and builds on
[TabiBERT](https://huggingface.co/boun-tabilab/TabiBERT) (Boğaziçi University TABILAB),
[vllm-sr/d3](https://huggingface.co/vllm-sr/d3) and [vllm-sr/d3-ultra](https://huggingface.co/vllm-sr/d3-ultra) (vLLM Semantic Router) and
[Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B), all licensed under Apache 2.0. The d3 prompt contract and the
non-causal attention hook in `pusula/d3model.py` follow vllm-sr/d3 and vllm-sr/d3-ultra (where they were adapted from
perplexity-ai/pplx-decider-v1.1-27b, Apache 2.0).
