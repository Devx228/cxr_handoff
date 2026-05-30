# References & Resources — CXR Report Generation Handoff (Supplement)

Companion to [`report.md`](./report.md) and [`code_snippets.md`](./code_snippets.md). Complete, categorized link list. Repo maintenance/popularity notes are approximate as of **late May 2026** — check the live repo for current status. "Official" = authored by the paper's authors; third-party reimplementations are flagged.

---

## A. Papers (with arXiv / DOI links)

### Vision-language models
- **MAIRA-2: Grounded Radiology Report Generation** — Bannur, Bouzid, et al., 2024. [arXiv:2406.04449](https://arxiv.org/abs/2406.04449) · [HTML](https://arxiv.org/html/2406.04449v1)
- **MAIRA-1: A specialised large multimodal model for radiology report generation** — Hyland et al., 2023. [arXiv:2311.13668](https://arxiv.org/abs/2311.13668)
- **CheXagent: Towards a Foundation Model for Chest X-Ray Interpretation** — Chen et al., 2024. [arXiv:2401.12208](https://arxiv.org/abs/2401.12208) · [OpenReview](https://openreview.net/forum?id=P3LOmrZWGR)
- **MedGemma Technical Report** — Sellergren et al., 2025. [arXiv:2507.05201](https://arxiv.org/abs/2507.05201) · [HTML v4](https://arxiv.org/html/2507.05201v4)
- **LLaVA-Rad / Towards a clinically accessible radiology foundation model** — Zambrano Chaves et al., 2025. [arXiv:2412.10337](https://arxiv.org/pdf/2412.10337)
- **M4CXR** — Park et al., 2024. [arXiv:2408.16213](https://arxiv.org/abs/2408.16213) · clinical comparison study: [MDPI J. Clin. Med. 13(23):7057](https://www.mdpi.com/2077-0383/13/23/7057)
- **RGRG — Interactive and Explainable Region-Guided Radiology Report Generation** — Tanida et al., CVPR 2023. [arXiv:2304.08295](https://arxiv.org/abs/2304.08295)
- **Rad-DINO: Exploring Scalable Medical Image Encoders Beyond Text Supervision** — Pérez-García et al., 2024 (Nature Machine Intelligence 2025). [arXiv:2401.10815](https://arxiv.org/abs/2401.10815)
- **Med-PaLM M / Towards Generalist Biomedical AI** — Tu et al., 2023. [arXiv:2307.14334](https://arxiv.org/abs/2307.14334)
- **CXR-LLaVA** — 2024. [PMC12166004](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12166004/)
- **RadFM / Towards Generalist Foundation Model for Radiology** — Wu et al., 2023. [arXiv:2308.02463](https://arxiv.org/abs/2308.02463)
- **CheXOne** (reasoning-enabled CXR VLM) — Stanford, 2025/2026. [HF model card](https://huggingface.co/StanfordAIMI/CheXOne)

### Evaluation metrics
- **Evaluating progress in automatic chest X-ray radiology report generation** (RadGraph F1 + RadCliQ validation) — Yu et al., *Patterns* 4(9):100802, 2023. [Cell PDF](https://www.cell.com/patterns/pdf/S2666-3899(23)00157-5.pdf) · [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2666389923001575)
- **GREEN: Generative Radiology Report Evaluation and Error Notation** — Ostmeier et al., EMNLP Findings 2024. [arXiv:2405.03595](https://arxiv.org/abs/2405.03595) · [HTML](https://arxiv.org/html/2405.03595v1)
- **RadGraph-XL: A Large-Scale Expert-Annotated Dataset for Entity and Relation Extraction** — Delbrouck et al., ACL Findings 2024. (see [radgraph repo](https://github.com/Stanford-AIMI/radgraph))
- **RadFact** — introduced with MAIRA-2 ([arXiv:2406.04449](https://arxiv.org/abs/2406.04449)); released in the [microsoft/maira](https://github.com/microsoft/maira) repo.
- **S-RRG-Bench: Structured radiology report generation with fine-grained evaluation** — 2025. [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2950162825000396)

### Alternative / hybrid architectures
- **LaB-RAG: Label Boosted Retrieval Augmented Generation for Radiology Report Generation** — Song et al., 2024. [arXiv:2411.16523](https://arxiv.org/html/2411.16523v1) · [PDF](https://arxiv.org/pdf/2411.16523)
- **FactMM-RAG / Fact-Aware Multimodal Retrieval Augmentation** — Sun et al., NAACL 2025. [arXiv:2407.15268](https://arxiv.org/html/2407.15268v1)
- **CXR-RePaiR** (retrieval) — Endo et al., ML4H 2021. [repo](https://github.com/rajpurkarlab/CXR-RePaiR)
- **CXR-ReDonE / Removing prior references** (+ MIMIC-PRO) — Ramesh et al., NeurIPS 2022. [arXiv:2210.06340](https://arxiv.org/abs/2210.06340) · [repo](https://github.com/rajpurkarlab/CXR-ReDonE)
- **CXR-RePaiR-Gen** (RAG + LLM) — Ranjit et al., 2023. [arXiv:2305.03660](https://arxiv.org/abs/2305.03660)
- **X-REM** (image-text-matching retrieval) — [repo](https://github.com/rajpurkarlab/X-REM)
- **KARGEN: Knowledge-enhanced report generation with LLMs** — Li et al., MICCAI 2024. [arXiv:2409.05370](https://arxiv.org/abs/2409.05370)
- **Style-Aware Radiology Report Generation with RadGraph and Few-Shot Prompting** — Yan et al., EMNLP Findings 2023. [arXiv:2310.17811](https://ar5iv.labs.arxiv.org/html/2310.17811) · [OpenReview PDF](https://openreview.net/pdf?id=54WhV6RTzi)
- **RadFlag: hallucination flagging** — Zhang et al., ML4H/PMLR 2025. [arXiv:2411.00299](https://arxiv.org/abs/2411.00299)
- **FactCheXcker: measurement-hallucination correction** — 2024. [arXiv:2411.18672](https://arxiv.org/abs/2411.18672)
- **MedRAX: Medical Reasoning Agent for Chest X-ray** — Fallahpour et al., ICML 2025. [arXiv:2502.02673](https://arxiv.org/html/2502.02673v2) · [Emergent Mind summary](https://www.emergentmind.com/papers/2502.02673)
- **MAIRA-Seg: segmentation-aware MLLM** — 2024. [arXiv:2411.11362](https://arxiv.org/abs/2411.11362)
- **IHRAS (interpretable hybrid pipeline)** — MDPI Bioengineering 12(8):795, 2025. [MDPI](https://www.mdpi.com/2306-5354/12/8/795)

### Classifiers
- **CheXzero / Expert-level zero-shot detection** — Tiu et al., *Nature Biomedical Engineering* 6(12):1399–1406, 2022. [DOI:10.1038/s41551-022-00936-9](https://doi.org/10.1038/s41551-022-00936-9)
- **CheXNet** — Rajpurkar et al., 2017. [arXiv:1711.05225](https://arxiv.org/abs/1711.05225)
- **TorchXRayVision** — Cohen et al., MIDL 2022. [arXiv:2111.00595](https://arxiv.org/abs/2111.00595)
- **Zero-shot CLIP for CXR (MoCoCLIP cross-dataset replication)** — 2025. [arXiv:2503.13134](https://arxiv.org/html/2503.13134v1)

### Surveys / cross-cutting
- **Limitations of Public Chest Radiography Datasets for AI** — Rafferty & Rajan, 2025. [arXiv:2509.15107](https://arxiv.org/pdf/2509.15107)
- **Recent Progress in Deep Learning for Chest X-Ray Report Generation** — MDPI BioMedInformatics 6(1):3. [MDPI](https://www.mdpi.com/2673-7426/6/1/3)

---

## B. Code repositories (maintenance notes approximate)

| Repo | Purpose | Official? | Notes |
|---|---|---|---|
| [Stanford-AIMI/CheXagent](https://github.com/Stanford-AIMI/CheXagent) | CheXagent FM + CheXbench | ✅ | Active; multi-task helper class |
| [microsoft/LLaVA-Rad](https://github.com/microsoft/LLaVA-Rad) | LLaVA-Rad training/inference/eval | ✅ | Forked `llava` package; research-only |
| [microsoft/maira](https://github.com/microsoft/maira) | RadFact evaluation framework | ✅ | RadFact lives here |
| [mlmed/torchxrayvision](https://github.com/mlmed/torchxrayvision) | CXR classifiers/datasets | ✅ | Mature, Apache-2.0, widely used |
| [rajpurkarlab/CXR-Report-Metric](https://github.com/rajpurkarlab/CXR-Report-Metric) | RadCliQ-v1, RadGraph, CheXbert, Semb | ✅ | Canonical metric repo |
| [Stanford-AIMI/radgraph](https://github.com/Stanford-AIMI/radgraph) | `F1RadGraph` (radgraph-xl) | ✅ | `pip install radgraph` |
| [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN) | GREEN metric | ✅ | `pip install green-score` |
| [jbdel/RadEval](https://github.com/jbdel/RadEval) | Unified RRG evaluator | ✅(community) | `pip install RadEval`; wraps many metrics |
| [stanfordmlgroup/CheXbert](https://github.com/stanfordmlgroup/CheXbert) | CheXbert labeler | ✅ | Needs `chexbert.pth` checkpoint |
| [rajpurkarlab/CheXzero](https://github.com/rajpurkarlab/CheXzero) | Zero-shot CLIP classifier | ✅ | CLIP-prompt API (not xrv interface) |
| [rajpurkarlab/RadFlag](https://github.com/rajpurkarlab/RadFlag) | Hallucination flagging | ✅ | Method from arXiv:2411.00299 |
| [rajpurkarlab/CXR-RePaiR](https://github.com/rajpurkarlab/CXR-RePaiR) | Retrieval RRG | ✅ | Needs MIMIC-CXR |
| [rajpurkarlab/CXR-ReDonE](https://github.com/rajpurkarlab/CXR-ReDonE) | Prior-reference removal + MIMIC-PRO | ✅ | |
| [rajpurkarlab/X-REM](https://github.com/rajpurkarlab/X-REM) | ITM-based retrieval | ✅ | |
| [bowang-lab/MedRAX](https://github.com/bowang-lab/MedRAX) | Agentic CXR tool-use | ✅ | ICML 2025; ChestAgentBench |
| [ttanida/rgrg](https://github.com/ttanida/rgrg) | Region-guided generation | ✅ | CVPR 2023 |
| [MIT-LCP/mimic-cxr](https://github.com/MIT-LCP/mimic-cxr/tree/master/txt) | Report section parser | ✅ | Use for Findings/Impression extraction |

---

## C. Model weights (Hugging Face / official) with licenses

| Model | Weights | License | Use |
|---|---|---|---|
| MedGemma 4B-IT | [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it) | [HAI-DEF terms](https://developers.google.com/health-ai-developer-foundations/terms) | research + commercial w/ conditions |
| MedGemma 1.5 4B-IT | [google/medgemma-1.5-4b-it](https://huggingface.co/google/medgemma-1.5-4b-it) | HAI-DEF terms | newest (Jan 2026) |
| MedGemma 27B-text | [google/medgemma-27b-text-it](https://huggingface.co/google/medgemma-27b-text-it) | HAI-DEF terms | text LLM for hybrids |
| MAIRA-2 | [microsoft/maira-2](https://huggingface.co/microsoft/maira-2) | [MSRLA](https://huggingface.co/microsoft/maira-2/blob/main/LICENSE) | **research only**; gated |
| RAD-DINO | [microsoft/rad-dino](https://huggingface.co/microsoft/rad-dino) | MSR license | encoder for RAG/hybrids |
| RAD-DINO-MAIRA-2 | [microsoft/rad-dino-maira-2](https://huggingface.co/microsoft/rad-dino-maira-2) | research only | MAIRA-2's encoder |
| CheXagent-8b | [StanfordAIMI/CheXagent-8b](https://huggingface.co/StanfordAIMI/CheXagent-8b) | **MIT** | most permissive VLM here |
| CheXagent-2-3b | [StanfordAIMI/CheXagent-2-3b](https://huggingface.co/StanfordAIMI/CheXagent-2-3b) | **CC-BY-NC-4.0** (encoder) | **non-commercial** |
| CheXagent-2-3b-srrg | [findings](https://huggingface.co/StanfordAIMI/CheXagent-2-3b-srrg-findings) / [impression](https://huggingface.co/StanfordAIMI/CheXagent-2-3b-srrg-impression) | CC-BY-NC-4.0 | section-tuned |
| LLaVA-Rad | [microsoft/llava-rad](https://huggingface.co/microsoft/llava-rad) | research only (LLaMA/Vicuna/GPT-4) | Findings-only |
| MedVersa | [hyzhou/MedVersa](https://huggingface.co/hyzhou/MedVersa) | research (check card) | generalist; RadFlag base |
| GREEN judge | [StanfordAIMI/GREEN-radllama2-7b](https://huggingface.co/StanfordAIMI/GREEN-radllama2-7b) | research | metric model |
| TorchXRayVision DenseNet | [torchxrayvision/densenet121-res224-all](https://huggingface.co/torchxrayvision/densenet121-res224-all) | Apache-2.0 | classifier (18 labels) |
| BiomedCLIP | [microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) | MSR license | encoder |
| Mistral-7B-Instruct | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | **Apache-2.0** | frozen generator |
| Llama-3.1-8B-Instruct | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Llama Community License | generator/judge |
| ChexFract (fracture) | [AIRI-Institute/chexfract-chexagent](https://huggingface.co/AIRI-Institute/chexfract-chexagent) | NC (CC-BY-NC + MSRLA) | fracture specialist |

---

## D. Datasets (access portals + DUA)

| Dataset | Portal | Access |
|---|---|---|
| MIMIC-CXR | [physionet.org/content/mimic-cxr](https://physionet.org/content/mimic-cxr/) | Credentialed + DUA + CITI training |
| MIMIC-CXR-JPG | [physionet.org/content/mimic-cxr-jpg](https://physionet.org/content/mimic-cxr-jpg/) | Credentialed + DUA |
| MS-CXR (grounding) | [physionet.org/content/ms-cxr](https://physionet.org/content/ms-cxr/) | Credentialed |
| CheXpert / CheXpert Plus | [Stanford AIMI](https://stanfordaimi.azurewebsites.net/) | Registration |
| PadChest / PadChest-GR | [BIMCV PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) | Registration / research-use |
| VinDr-CXR | [physionet.org/content/vindr-cxr](https://physionet.org/content/vindr-cxr/) | Credentialed |
| NIH ChestX-ray14 | [NIH Box](https://nihcc.app.box.com/v/ChestXray-NIHCC) | Open |
| IU X-Ray / OpenI | [openi.nlm.nih.gov](https://openi.nlm.nih.gov/) | Open (CC) |
| BIMCV-COVID19 | [BIMCV](https://bimcv.cipf.es/bimcv-projects/bimcv-covid19/) | Registration |
| RadGraph annotations | [physionet.org/content/radgraph](https://physionet.org/content/radgraph/1.0.0/) · [radgraph-xl](https://physionet.org/content/radgraph-xl/1.0.0/) | Credentialed |

---

## E. Evaluation tooling (install reference)

```bash
pip install radgraph          # F1RadGraph (entity+relation), model_type="radgraph-xl"
pip install green-score       # GREEN(model_name, output_dir); LLM-based error metric
pip install RadEval           # unified: radgraph, bleu, bertscore, green, srr-bert, ratescore
pip install bert-score        # BERTScore
pip install sacrebleu rouge-score   # BLEU-4 / ROUGE-L (secondary)
# RadCliQ-v1 + CheXbert F1: clone github.com/rajpurkarlab/CXR-Report-Metric and get chexbert.pth
```

- **Leaderboard:** [ReXrank](https://rexrank.ai/) — the independent RRG leaderboard (Harvard Rajpurkar Lab); submit predictions to compare on a common protocol.

---

## F. Background reading / tutorials

- [ReXrank leaderboard & methodology](https://rexrank.ai/) — current SOTA snapshot + metric definitions.
- [MedGemma HAI-DEF docs](https://developers.google.com/health-ai-developer-foundations/medgemma) — fine-tuning guides, model cards.
- [Mecha-Health: Evaluating automated radiology reports](https://www.mecha-health.ai/blog/Evaluating-automated-radiology-reports) — accessible overview of why NLG metrics fail and what to use instead.
- [MedRAX project site](https://medrax.org/) — agentic pipeline + ChestAgentBench, 18-condition coverage.
- [TorchXRayVision docs](https://mlmed.org/torchxrayvision/models.html) — model zoo, pathology lists, feature extraction.
- [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN) — worked examples of interpretable error notation.

---

*End of `references.md`. Back to [`report.md`](./report.md) · code in [`code_snippets.md`](./code_snippets.md).*
