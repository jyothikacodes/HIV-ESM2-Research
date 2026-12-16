# Verified References & Bibliographic Metadata

This document centralizes verified citations for the protein language model backbone, genotype-phenotype dataset and assays, drug-resistance mutation annotations, upstream HIV-ESM-2 codebase, and statistical/machine-learning software used in **EXP-401** and **EXP-402**.

---

## 1. Protein Language Models

1. **ESM-2 (`esm2_t33_650M_UR50D` backbone used for per-residue embeddings):**
   Lin, Z., Akin, H., Rao, R., Hie, B., Zhu, Z., Lu, W., Smetanin, N., Verkuil, R., Kabeli, O., Shmueli, Y., Dos Santos Costa, A., Fazel-Zarandi, M., Sercu, T., Candido, S., & Rives, A. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, **379**(6637), 1123–1130. DOI: [`10.1126/science.ade2574`](https://doi.org/10.1126/science.ade2574).
2. **ESM-1b (foundational ESM unsupervised protein representation study):**
   Rives, A., Meier, J., Sercu, T., Goyal, S., Lin, Z., Liu, J., Guo, D., Ott, M., Zitnick, C. L., Ma, J., & Fergus, R. (2021). Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. *Proceedings of the National Academy of Sciences*, **118**(15). DOI: [`10.1073/pnas.2016239118`](https://doi.org/10.1073/pnas.2016239118).

---

## 2. Stanford HIVDB, Phenotypic Assay & Drug-Resistance Annotations

*(Distinguishing the online data portal from peer-reviewed database, assay, and mutation-list publications.)*

3. **Stanford HIV Drug Resistance Database (Web Portal):**
   Stanford University HIV Drug Resistance Database (HIVDB) — Genotype-Phenotype Dataset Portal: <https://hivdb.stanford.edu/pages/genopheno.dataset.html> (Main portal: <https://hivdb.stanford.edu/>). Dataset access/snapshot date: **November 16, 2026** (`2026-11-16`; SHA-256 checksums recorded in [`data/derived/preprocessing_manifest.json`](../data/derived/preprocessing_manifest.json)).
4. **Stanford HIVDB (Primary RT/Protease Database Publication):**
   Rhee, S.-Y., Gonzales, M. J., Kantor, R., Betts, B. J., Ravela, J., & Shafer, R. W. (2003). Human immunodeficiency virus reverse transcriptase and protease sequence database. *Nucleic Acids Research*, **31**(1), 298–303. DOI: [`10.1093/nar/gkg100`](https://doi.org/10.1093/nar/gkg100) | PMID: `12520007` | PMCID: `PMC165547`.
5. **Stanford HIVDB Rationale & Genotype-Phenotype Uses:**
   Shafer, R. W. (2006). Rationale and uses of a public HIV drug-resistance database. *The Journal of Infectious Diseases*, **194**(Suppl. 1), S51–S58. DOI: [`10.1086/505356`](https://doi.org/10.1086/505356).
6. **PhenoSense Drug Susceptibility Assay Methodology:**
   Petropoulos, C. J., Parkin, N. T., Limoli, K. L., Lie, Y. S., Wrin, T., Huang, W., Tian, H., Smith, D., Winslow, G. A., Capon, D. J., & Whitcomb, J. M. (2000). A novel phenotypic drug susceptibility assay for human immunodeficiency virus type 1. *Antimicrobial Agents and Chemotherapy*, **44**(4), 920–928. DOI: [`10.1128/AAC.44.4.920-928.2000`](https://doi.org/10.1128/AAC.44.4.920-928.2000).
7. **IAS–USA 2022 Drug Resistance Mutations (`src/interpretability/drm_annotations.py`):**
   Wensing, A. M., Calvez, V., Ceccherini-Silberstein, F., Charpentier, C., Günthard, H. F., Paredes, R., Shafer, R. W., & Richman, D. D. (2022). 2022 Update of the Drug Resistance Mutations in HIV-1. *Topics in Antiviral Medicine*, **30**(4), 559–574. PMID: [`36375130`](https://pubmed.ncbi.nlm.nih.gov/36375130/) | PMCID: [`PMC9681141`](https://pmc.ncbi.nlm.nih.gov/articles/PMC9681141/). *(Indexed via PubMed/PMC; *Topics in Antiviral Medicine* articles do not carry a Crossref DOI.)*

---

## 3. Prior HIV-ESM-2 Benchmark & Upstream Software

8. **Farquhar (2026) Peer-Reviewed Article:**
   Farquhar, H. (2026). Protein language model embeddings improve HIV drug resistance prediction: a comprehensive benchmark with attention-based interpretability. *Bioinformatics*, **42**(5), btag260. DOI: [`10.1093/bioinformatics/btag260`](https://doi.org/10.1093/bioinformatics/btag260).
9. **Farquhar `HIV-ESM-2` Software & Archive (Upstream MIT Dependency):**
   Farquhar, H. `HIV-ESM-2` (`v1.0.2` adapted under MIT License in [`LICENSE`](../LICENSE); Zenodo `v1.0.3` DOI: [`10.5281/zenodo.19466629`](https://doi.org/10.5281/zenodo.19466629); GitHub: <https://github.com/hayden-farquhar/HIV-ESM-2>).

> [!IMPORTANT]
> **Non-Comparability Disclosure:** Because dataset curation (`5,846` unified panels vs. per-drug cohorts), cross-validation split construction (Track B exact-sequence-disjoint `sequence_hash_md5` grouping vs. non-unified/stratified CV), and unobserved-drug missingness differ, published `0.968` ROC-AUC figures in Farquhar (2026) must **not** be directly benchmarked against EXP-401 or EXP-402 Track B results.

---

## 4. Machine Learning & Statistical Libraries

10. **PyTorch:**
    Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E. Z., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. In *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*, pp. 8024–8035. DOI: [`10.48550/arXiv.1912.01703`](https://doi.org/10.48550/arXiv.1912.01703).
11. **XGBoost (`M07_Matched`):**
    Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD 2016)*. DOI: [`10.1145/2939672.2939785`](https://doi.org/10.1145/2939672.2939785).
12. **scikit-learn:**
    Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, **12**, 2825–2830. PDF: <http://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf> | arXiv DOI: [`10.48550/arXiv.1201.0490`](https://doi.org/10.48550/arXiv.1201.0490).
