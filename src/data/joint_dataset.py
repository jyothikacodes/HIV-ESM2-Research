"""Portable data loading, rare-mutation weighting, and fast RAM-cached batches."""

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from torch.utils.data import Dataset

from src.utilities.paths import (
    get_embeddings_dir,
    get_processed_dir,
    get_ref_embeddings_dir,
)

DRUG_ORDER: List[str] = [
    "ATV", "DRV", "FPV", "IDV", "LPV", "NFV", "SQV", "TPV",
    "3TC", "ABC", "AZT", "D4T", "DDI", "TDF",
    "EFV", "ETR", "NVP", "RPV",
]
DRUG_TO_IDX: Dict[str, int] = {d: i for i, d in enumerate(DRUG_ORDER)}

DRUG_CLASSES: Dict[str, List[str]] = {
    "PI": ["ATV", "DRV", "FPV", "IDV", "LPV", "NFV", "SQV", "TPV"],
    "NRTI": ["3TC", "ABC", "AZT", "D4T", "DDI", "TDF"],
    "NNRTI": ["EFV", "ETR", "NVP", "RPV"],
}
CLASS_ORDER: List[str] = ["PI", "NRTI", "NNRTI"]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASS_ORDER)}
DRUG_TO_CLASS: Dict[str, str] = {d: c for c, ds in DRUG_CLASSES.items() for d in ds}
DRUG_TO_CLASS_IDX: List[int] = [CLASS_TO_IDX[DRUG_TO_CLASS[d]] for d in DRUG_ORDER]
DRUG_TO_GENE: Dict[str, str] = {d: ("PI" if DRUG_TO_CLASS[d] == "PI" else "RT") for d in DRUG_ORDER}
GENE_TO_IDX: Dict[str, int] = {"PI": 0, "RT": 1}

HIV_PROTEASE_REFERENCE = (
    "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYD"
    "QILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
)
HIV_RT_REFERENCE = (
    "PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPV"
    "FAIKKKDSTKWRKLVDFRELNKRTQDFWEVQLGIPHPAGLKKKKSVTVLDVGDAYFSVPL"
    "DEDFRKYTAFTIPSINNETPGIRYQYNVLPQGWKGSPAIFQSSMTKILEPFRKQNPDIVI"
    "YQYMDDLYVGSDLEIGQHRTKIEELRQHLLRWGFTTPDKKHQKEPPFLWMGYELHPDKWT"
)
STANDARD_AAS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: idx for idx, aa in enumerate(STANDARD_AAS)}


def md5_sequence(seq: str) -> str:
    """Return lowercase MD5 hex digest for a canonical amino-acid sequence."""
    return hashlib.md5(seq.strip().upper().encode("utf-8")).hexdigest()


def compute_fold_mutation_frequencies(
    sequences: Sequence[str],
    reference: str,
) -> np.ndarray:
    """Compute position-specific amino-acid frequencies strictly from training sequences."""
    seq_len = len(reference)
    counts = np.zeros((seq_len, len(STANDARD_AAS)), dtype=np.float64)
    n_seqs = max(len(sequences), 1)
    for seq in sequences:
        for pos in range(min(len(seq), seq_len)):
            aa = seq[pos]
            if aa in AA_TO_IDX:
                counts[pos, AA_TO_IDX[aa]] += 1.0
    return counts / float(n_seqs)


def compute_rare_weights_for_sequences(
    sequences: Sequence[str],
    reference: str,
    train_frequencies: np.ndarray,
    epsilon: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute non-reference mutation mask and inverse-frequency rarity weights."""
    seq_len = len(reference)
    n = len(sequences)
    mut_mask = np.zeros((n, seq_len), dtype=np.float32)
    rare_weights = np.ones((n, seq_len), dtype=np.float32)
    for row_idx, seq in enumerate(sequences):
        for pos in range(min(len(seq), seq_len)):
            aa = seq[pos]
            if aa != reference[pos] and aa in AA_TO_IDX:
                mut_mask[row_idx, pos] = 1.0
                freq = float(train_frequencies[pos, AA_TO_IDX[aa]])
                rare_weights[row_idx, pos] = np.float32(1.0 / (freq + epsilon))
    return mut_mask, rare_weights


def load_source_panels(
    cache_in_ram: bool = False,
    processed_dir: Optional[Path] = None,
    embeddings_dir: Optional[Path] = None,
    ref_embeddings_dir: Optional[Path] = None,
) -> Dict[str, dict]:
    """
    Load local processed phenotypes, FASTA sequences, and pre-extracted ESM-2
    per-residue embeddings from configurable directories.
    """
    pdir = get_processed_dir(processed_dir)
    edir = get_embeddings_dir(embeddings_dir)
    rdir = get_ref_embeddings_dir(ref_embeddings_dir)

    panels = {}
    for source_panel in ["PI", "NRTI", "NNRTI"]:
        pheno = pd.read_csv(pdir / f"{source_panel}_phenotypes.csv")
        records = list(SeqIO.parse(pdir / f"{source_panel}_sequences.fasta", "fasta"))
        seqs = [str(r.seq).strip().upper() for r in records]
        fasta_ids = [str(r.id) for r in records]
        emb_path = edir / f"{source_panel}_per_residue.npy"
        if cache_in_ram:
            emb = np.load(emb_path, mmap_mode=None)
            if emb.dtype != np.float32:
                emb = emb.astype(np.float32, copy=False)
            emb_tensor = torch.from_numpy(np.ascontiguousarray(emb))
        else:
            emb = np.load(emb_path, mmap_mode="r")
            emb_tensor = None
        ref_name = "PI_ref_per_residue.npy" if source_panel == "PI" else "RT_ref_per_residue.npy"
        ref_emb = np.load(rdir / ref_name, mmap_mode=None if cache_in_ram else "r")
        ref_seq = HIV_PROTEASE_REFERENCE if source_panel == "PI" else HIV_RT_REFERENCE
        assert len(pheno) == len(seqs) == emb.shape[0], f"Row mismatch in {source_panel}"
        assert emb.shape[1] == len(ref_seq) == ref_emb.shape[0], f"Seq len mismatch in {source_panel}"
        panels[source_panel] = {
            "phenotypes": pheno,
            "sequences": seqs,
            "fasta_ids": fasta_ids,
            "embeddings": emb,
            "embeddings_tensor": emb_tensor,
            "ref_embedding": ref_emb,
            "ref_sequence": ref_seq,
        }
    return panels


class JointMultidrugDataset(Dataset):
    """
    Fast pre-indexed dataset for unified PI (99 aa) + RT (240 aa) multi-drug training.
    Precomputes fold-local mutation masks, inverse-frequency rarity weights, and
    masked 18-drug binary / continuous log10(FC) supervision tensors once per split.
    """

    PANEL_ORDER = ("PI", "NRTI", "NNRTI")
    PANEL_TO_ID = {"PI": 0, "NRTI": 1, "NNRTI": 2}

    def __init__(
        self,
        sample_df: pd.DataFrame,
        panels: Dict[str, dict],
        pi_train_freqs: np.ndarray,
        rt_train_freqs: np.ndarray,
        max_len: int = 240,
        cutoff_fc: float = 3.0,
    ) -> None:
        self.df = sample_df.reset_index(drop=True)
        self.panels = panels
        self.max_len = max_len
        self.train_freqs = {"PI": pi_train_freqs, "RT": rt_train_freqs}

        n = len(self.df)
        gene_classes = self.df["gene_class"].astype(str).tolist()
        self.panel_ids = np.array([self.PANEL_TO_ID[g] for g in gene_classes], dtype=np.int64)
        self.sample_idxs = self.df["sample_idx"].astype(np.int64).to_numpy()
        self.gene_ids_np = np.array([0 if g == "PI" else 1 for g in gene_classes], dtype=np.int64)
        self.gene_ids_t = torch.from_numpy(self.gene_ids_np)

        d_emb = int(panels["PI"]["embeddings"].shape[2])
        self._panel_embs = []
        self._panel_embs_t: List[Optional[torch.Tensor]] = []
        for pname in self.PANEL_ORDER:
            pdict = panels[pname]
            emb_t = pdict.get("embeddings_tensor")
            if emb_t is None and isinstance(pdict["embeddings"], np.ndarray) and type(pdict["embeddings"]) is np.ndarray:
                arr = pdict["embeddings"]
                if arr.dtype != np.float32:
                    arr = arr.astype(np.float32, copy=False)
                emb_t = torch.from_numpy(np.ascontiguousarray(arr))
            self._panel_embs.append(pdict["embeddings"])
            self._panel_embs_t.append(emb_t)

        self.ref_pad = torch.zeros((2, max_len, d_emb), dtype=torch.float32)
        self.res_mask_by_gene = torch.zeros((2, max_len), dtype=torch.bool)
        for gene_id, pname in ((0, "PI"), (1, "NRTI")):
            ref_np = np.array(panels[pname]["ref_embedding"], dtype=np.float32, copy=True)
            seq_len = int(ref_np.shape[0])
            self.ref_pad[gene_id, :seq_len] = torch.from_numpy(ref_np)
            self.res_mask_by_gene[gene_id, :seq_len] = True

        self.mut_pad = torch.zeros((n, max_len), dtype=torch.float32)
        self.rare_pad = torch.ones((n, max_len), dtype=torch.float32)
        freqs_by_panel = {0: pi_train_freqs, 1: rt_train_freqs, 2: rt_train_freqs}
        for pid, pname in enumerate(self.PANEL_ORDER):
            rows = np.flatnonzero(self.panel_ids == pid)
            if len(rows) == 0:
                continue
            ref_seq = panels[pname]["ref_sequence"]
            seqs = [panels[pname]["sequences"][int(self.sample_idxs[r])] for r in rows]
            mm, rw = compute_rare_weights_for_sequences(seqs, ref_seq, freqs_by_panel[pid])
            seq_len = len(ref_seq)
            self.mut_pad[rows, :seq_len] = torch.from_numpy(mm)
            self.rare_pad[rows, :seq_len] = torch.from_numpy(rw)

        y_bin = np.zeros((n, len(DRUG_ORDER)), dtype=np.float32)
        y_fc = np.zeros((n, len(DRUG_ORDER)), dtype=np.float32)
        label_mask = np.zeros((n, len(DRUG_ORDER)), dtype=np.float32)

        for d_idx, drug in enumerate(DRUG_ORDER):
            fc_col = f"fc_{drug}"
            vals = pd.to_numeric(self.df[fc_col], errors="coerce").to_numpy(dtype=np.float64)
            finite = np.isfinite(vals)
            label_mask[finite, d_idx] = 1.0
            y_bin[finite, d_idx] = (vals[finite] >= cutoff_fc).astype(np.float32)
            y_fc[finite, d_idx] = np.log10(np.clip(vals[finite], 0.01, None)).astype(np.float32)

        self.y_bin = y_bin
        self.y_fc = y_fc
        self.label_mask = label_mask
        self.y_bin_t = torch.from_numpy(y_bin)
        self.y_fc_t = torch.from_numpy(y_fc)
        self.label_mask_t = torch.from_numpy(label_mask)

    def __len__(self) -> int:
        return len(self.sample_idxs)

    def _gather_e_pat_sample(self, pid: int, s_idx: int) -> torch.Tensor:
        emb_t = self._panel_embs_t[pid]
        if emb_t is not None:
            src = emb_t[s_idx]
            seq_len = int(src.shape[0])
            if seq_len == self.max_len:
                return src.clone()
            out = torch.zeros((self.max_len, src.shape[1]), dtype=torch.float32)
            out[:seq_len] = src
            return out
        src_np = np.array(self._panel_embs[pid][s_idx], dtype=np.float32, copy=True)
        seq_len = int(src_np.shape[0])
        out_np = np.zeros((self.max_len, src_np.shape[1]), dtype=torch.float32)
        out_np[:seq_len] = src_np
        return torch.from_numpy(out_np)

    def __getitem__(self, idx: int) -> dict:
        pid = int(self.panel_ids[idx])
        s_idx = int(self.sample_idxs[idx])
        gene_id = int(self.gene_ids_np[idx])
        return {
            "e_pat": self._gather_e_pat_sample(pid, s_idx),
            "e_ref": self.ref_pad[gene_id],
            "mut_mask": self.mut_pad[idx],
            "rare_weights": self.rare_pad[idx],
            "residue_mask": self.res_mask_by_gene[gene_id],
            "gene_id": self.gene_ids_t[idx],
            "y_bin": self.y_bin_t[idx],
            "y_fc": self.y_fc_t[idx],
            "label_mask": self.label_mask_t[idx],
        }

    def iter_batches(
        self,
        batch_size: int = 64,
        shuffle: bool = False,
        generator: Optional[torch.Generator] = None,
        include_e_ref: bool = True,
        reuse_buffer: bool = True,
    ):
        """Yield contiguous mini-batches synchronously with optional buffer reuse."""
        n = len(self.sample_idxs)
        if n == 0:
            return
        if shuffle:
            order = torch.randperm(n, generator=generator).numpy()
        else:
            order = np.arange(n, dtype=np.int64)

        d_emb = int(self.ref_pad.shape[2])
        all_ram_cached = all(t is not None for t in self._panel_embs_t)
        e_pat_buf = (
            torch.empty((min(batch_size, n), self.max_len, d_emb), dtype=torch.float32)
            if reuse_buffer
            else None
        )

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_idx = order[start:end]
            cur_bs = end - start

            if e_pat_buf is not None:
                e_pat = e_pat_buf[:cur_bs]
                e_pat.zero_()
            else:
                e_pat = torch.zeros((cur_bs, self.max_len, d_emb), dtype=torch.float32)

            b_pids = self.panel_ids[b_idx]
            b_sidxs = self.sample_idxs[b_idx]
            if all_ram_cached:
                for pid in (0, 1, 2):
                    pos = np.flatnonzero(b_pids == pid)
                    if len(pos) == 0:
                        continue
                    src_t = self._panel_embs_t[pid]
                    seq_len = int(src_t.shape[1])
                    pos_t = torch.from_numpy(pos)
                    s_t = torch.from_numpy(b_sidxs[pos])
                    e_pat[pos_t, :seq_len, :] = src_t.index_select(0, s_t)
            else:
                for i in range(cur_bs):
                    pid = int(b_pids[i])
                    s_idx = int(b_sidxs[i])
                    src_np = np.array(self._panel_embs[pid][s_idx], dtype=np.float32, copy=True)
                    seq_len = int(src_np.shape[0])
                    e_pat[i, :seq_len, :] = torch.from_numpy(src_np)

            b_idx_t = torch.from_numpy(b_idx)
            gene_ids = self.gene_ids_t.index_select(0, b_idx_t)
            batch = {
                "e_pat": e_pat,
                "mut_mask": self.mut_pad.index_select(0, b_idx_t),
                "rare_weights": self.rare_pad.index_select(0, b_idx_t),
                "residue_mask": self.res_mask_by_gene.index_select(0, gene_ids),
                "gene_id": gene_ids,
                "y_bin": self.y_bin_t.index_select(0, b_idx_t),
                "y_fc": self.y_fc_t.index_select(0, b_idx_t),
                "label_mask": self.label_mask_t.index_select(0, b_idx_t),
            }
            if include_e_ref:
                batch["e_ref"] = self.ref_pad.index_select(0, gene_ids)
            yield batch
