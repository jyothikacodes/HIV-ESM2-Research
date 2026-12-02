"""
Unified, Leakage-Safe Sequence Preprocessing and Coordinate Mapping Pipeline
for HIV-1 Drug Resistance Prediction.

This module provides the authoritative preprocessing pipeline approved for
HIV-ESM2-EnhancedResearch:
1. Natural fragment sequence reconstruction without synthetic wildtype imputation.
2. Unbiased mixture mapping to 'X' with complete quasispecies metadata preservation.
3. Accurate T69 insertion parsing from CompMutList and dynamic coordinate propagation.
4. Correct cumulative reference-to-token coordinate mapping accounting for BOS/EOS.
5. Dual hashing (biological profile and ESM-2 input sequence).
6. Transitive connected-component cross-validation clustering.
7. Validated deduplication for TDF records.
"""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

# Canonical HXB2 Reference Sequences
HXB2_PROTEASE = (
    "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYD"
    "QILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
)  # 99 aa

HXB2_RT_FULL = (
    "PISPIETVPVKLKPGMDGPKVKQWPLTEEKIKALVEICTEMEKEGKISKIGPENPYNTPV"
    "FAIKKKDSTKWRKLVDFRELNKRTQDFWEVQLGIPHPAGLKKKKSVTVLDVGDAYFSVPL"
    "DEDFRKYTAFTIPSINNETPGIRYQYNVLPQGWKGSPAIFQSSMTKILEPFRKQNPDIVI"
    "YQYMDDLYVGSDLEIGQHRTKIEELRQHLLRWGFTTPDKKHQKEPPFLWMGYELHPDKWT"
    "VQPIVLPEKDSWTVNDIQKLVGKLNWASQIYPGIKVRQLCKLLRGTKALTEVIPLTEEAE"
    "LELAENREILKEPVHGVYYDPSKDLIAEIQKQGQGQWTYQIYQEPFKNLKTGKYARMRGA"
    "HTNDVKQLTEAVQKITTESIVIWGKTPKFKLPIQKETWETWWTEYWQATWIPEWEFVNTP"
    "PLVKLWYQLEKEPIVGAETFYVDGAANRETKLGKAGYVTNRGRQKVVTLTDTTNQKTELQ"
    "AIYLALQDSGLEVNIVTDSQYALGIIQAQPDQSESELVNQIIEQLIKKEKVYLAWVPAHK"
    "GIGGNEQVDKLVSAGIRKVLFLDGIDKAQEEHEKYHSNWRAMASDFNLPPVVAKEIVASC"
)

CANONICAL_LENGTHS = {
    "PR": 99,
    "RT": 240,
}

HXB2_REFERENCES = {
    "PR": HXB2_PROTEASE,
    "RT": HXB2_RT_FULL[:240],
}


class State(str, Enum):
    OBSERVED = "OBSERVED"
    DELETION = "DELETION"
    UNSEQUENCED = "UNSEQUENCED"


@dataclass
class PositionCall:
    ref_pos: int                         # 1-based reference position (e.g. 1..99 or 1..240)
    state: State                         # OBSERVED | DELETION | UNSEQUENCED
    raw_val: str                         # Raw column string from dataset
    is_wildtype: bool = False
    is_mixture: bool = False
    mixture_alleles: str = ""            # Canonicalized alphabetical string (e.g. 'KR')
    observed_char: str = ""              # Single AA or reference AA if wildtype
    seq_char: Optional[str] = None       # Char in ESM-2 input sequence ('X' for mixture, None if del/unseq)
    seq_idx: Optional[int] = None        # 0-based index in natural sequence string s
    token_idx: Optional[int] = None      # 0-based index in ESM-2 tensor (Token 0 is BOS)


@dataclass
class InsertionRecord:
    ref_pos: int                         # Reference codon before insertion (always 69 in RT)
    base_aa: str                         # Amino acid substitution at codon 69
    ins_seq: str                         # Ordered inserted peptide sequence (e.g. 'SA')
    ins_token_indices: List[int] = field(default_factory=list)  # Token indices in ESM-2 input


@dataclass
class PreprocessedIsolate:
    seq_id: str
    gene: str
    raw_row: Dict[str, str]
    start_pos: int                       # 1-based first sequenced reference codon
    end_pos: int                         # 1-based last sequenced reference codon
    esm2_sequence: str                   # Reconstructed natural fragment passed to ESM-2
    position_calls: Dict[int, PositionCall]
    insertion: Optional[InsertionRecord]
    biological_profile_hash: str
    esm2_input_seq_hash: str
    has_mixture: bool = False
    has_deletion: bool = False
    has_insertion: bool = False
    has_n_term_truncation: bool = False
    has_c_term_truncation: bool = False
    internal_unsequenced_count: int = 0
    validation_errors: List[str] = field(default_factory=list)


def canonicalize_mixture(mixture_str: str) -> str:
    """Canonicalize a mixture string by sorting unique uppercase characters alphabetically."""
    clean = "".join(c.upper() for c in mixture_str if c.isalpha())
    return "".join(sorted(set(clean)))


def parse_t69_insertion(
    p69_val: str,
    comp_mut_list: str,
    ref_aa: str = "T"
) -> Tuple[str, str, Optional[str]]:
    """
    Parse codon 69 substitution and insertion sequence from P69 and CompMutList.

    Returns:
        (base_aa, ins_seq, error_message)
    """
    val = str(p69_val).strip() if p69_val is not None else ""
    mut_str = str(comp_mut_list).strip() if comp_mut_list is not None else ""

    # Look for insertion token in CompMutList matching T69<Sub>_<Ins> or 69<Sub>_<Ins>
    # e.g., T69S_SA, T69S_SS, T69A_VG, T69T_T, T69T_X
    ins_match = re.search(r"\b[A-Z]?69([A-Z])_([A-Z#]+)\b", mut_str)

    has_hash_in_col = "#" in val

    if has_hash_in_col:
        # P69 indicates an insertion
        if not ins_match:
            return (
                val[0].upper() if val and val[0].isalpha() else ref_aa,
                "",
                f"P69 contains '#' ({val!r}) but no T69 insertion token found in CompMutList: {mut_str!r}"
            )
        
        base_from_mut = ins_match.group(1).upper()
        ins_seq = ins_match.group(2).upper().replace("#", "")
        
        # Check base residue consistency
        base_from_col = val[0].upper() if val[0].isalpha() else ""
        if base_from_col and base_from_col != base_from_mut:
            return (
                base_from_mut,
                ins_seq,
                f"Base residue mismatch between P69 ({base_from_col}) and CompMutList ({base_from_mut})"
            )
        
        return (base_from_mut, ins_seq, None)
    
    else:
        # P69 does not contain '#'
        if ins_match:
            return (
                ref_aa,
                "",
                f"CompMutList has insertion ({ins_match.group(0)}) but P69 does not contain '#': {val!r}"
            )
        
        # Normal codon 69 (wildtype, point mutation, or mixture)
        if val in ("-", "", "."):
            base_aa = ref_aa
        elif val[0].isalpha():
            base_aa = val[0].upper()
        else:
            base_aa = ref_aa
            
        return (base_aa, "", None)


def reconstruct_and_map_isolate(
    row: Dict[str, str],
    gene: str
) -> PreprocessedIsolate:
    """
    Reconstruct natural sequenced fragment and compute exact coordinate mapping
    for a single raw isolate record.
    """
    gene = gene.upper()
    if gene not in CANONICAL_LENGTHS:
        raise ValueError(f"Unknown gene: {gene}. Expected PR or RT.")

    ref_len = CANONICAL_LENGTHS[gene]
    ref_seq = HXB2_REFERENCES[gene]
    pos_cols = [f"P{i}" for i in range(1, ref_len + 1)]
    seq_id = str(row.get("SeqID", "unknown"))

    # 1. Determine sequenced window (trimming terminal '.' primer regions)
    sequenced_positions = []
    for i, col in enumerate(pos_cols, 1):
        v = str(row.get(col, "")).strip()
        if v != ".":
            sequenced_positions.append(i)

    if not sequenced_positions:
        # Entire sequence is unsequenced
        empty_calls = {
            p: PositionCall(ref_pos=p, state=State.UNSEQUENCED, raw_val=".")
            for p in range(1, ref_len + 1)
        }
        return PreprocessedIsolate(
            seq_id=seq_id,
            gene=gene,
            raw_row=row,
            start_pos=1,
            end_pos=ref_len,
            esm2_sequence="",
            position_calls=empty_calls,
            insertion=None,
            biological_profile_hash=hashlib.sha256(b"empty").hexdigest(),
            esm2_input_seq_hash=hashlib.sha256(b"").hexdigest(),
        )

    start_pos = min(sequenced_positions)
    end_pos = max(sequenced_positions)
    has_n_term = start_pos > 1
    has_c_term = end_pos < ref_len

    # 2. Parse insertion at codon 69 if applicable
    insertion_rec: Optional[InsertionRecord] = None
    parsing_error: Optional[str] = None
    ins_len_at_69 = 0
    ins_seq_at_69 = ""
    base_aa_69 = "T"

    if gene == "RT" and 69 >= start_pos and 69 <= end_pos:
        p69_val = row.get("P69", "")
        compmut = row.get("CompMutList", "")
        base_aa_69, ins_seq_at_69, parsing_error = parse_t69_insertion(p69_val, compmut, ref_aa=ref_seq[68])
        ins_len_at_69 = len(ins_seq_at_69)

    # 3. First pass: classify states and determine deletion/insertion counts
    pos_states: Dict[int, State] = {}
    pos_raw: Dict[int, str] = {}
    pos_char_map: Dict[int, str] = {}
    is_mixture_map: Dict[int, bool] = {}
    mixture_alleles_map: Dict[int, str] = {}
    is_wt_map: Dict[int, bool] = {}
    internal_unseq_count = 0
    has_deletion = False
    has_mixture = False

    for p in range(1, ref_len + 1):
        col = f"P{p}"
        raw_v = str(row.get(col, "")).strip()
        pos_raw[p] = raw_v
        ref_aa = ref_seq[p - 1]

        if p < start_pos or p > end_pos:
            pos_states[p] = State.UNSEQUENCED
            is_wt_map[p] = False
            is_mixture_map[p] = False
            continue

        if raw_v == "~":
            pos_states[p] = State.DELETION
            has_deletion = True
            is_wt_map[p] = False
            is_mixture_map[p] = False
        elif raw_v == ".":
            # Internal unsequenced position
            pos_states[p] = State.UNSEQUENCED
            internal_unseq_count += 1
            is_wt_map[p] = False
            is_mixture_map[p] = False
        elif raw_v in ("-", ""):
            pos_states[p] = State.OBSERVED
            is_wt_map[p] = True
            is_mixture_map[p] = False
            pos_char_map[p] = ref_aa
        elif gene == "RT" and p == 69 and ins_len_at_69 > 0:
            pos_states[p] = State.OBSERVED
            is_wt_map[p] = (base_aa_69 == ref_aa)
            is_mixture_map[p] = False
            pos_char_map[p] = base_aa_69
        elif len(raw_v) > 1 and raw_v.isalpha():
            # Quasispecies mixture: map to 'X' for ESM-2, preserve mixture string
            pos_states[p] = State.OBSERVED
            has_mixture = True
            is_wt_map[p] = False
            is_mixture_map[p] = True
            mixture_alleles_map[p] = canonicalize_mixture(raw_v)
            pos_char_map[p] = "X"
        elif raw_v[0].isalpha():
            pos_states[p] = State.OBSERVED
            obs_c = raw_v[0].upper()
            is_wt_map[p] = (obs_c == ref_aa)
            is_mixture_map[p] = False
            pos_char_map[p] = obs_c
        else:
            # Fallback for unexpected characters (e.g. '*')
            pos_states[p] = State.OBSERVED
            is_wt_map[p] = False
            is_mixture_map[p] = False
            pos_char_map[p] = "X"

    # 4. Construct natural fragment sequence s and compute coordinate mapping
    # Formula: token_idx(P) = (P - start_pos + 1) - d(P) + i(P)
    seq_chars: List[str] = []
    position_calls: Dict[int, PositionCall] = {}

    for p in range(1, ref_len + 1):
        st = pos_states[p]
        raw_v = pos_raw[p]
        ref_aa = ref_seq[p - 1]

        if st == State.UNSEQUENCED:
            # Terminal or internal unsequenced: no token in s
            position_calls[p] = PositionCall(
                ref_pos=p,
                state=State.UNSEQUENCED,
                raw_val=raw_v,
                is_wildtype=False,
                is_mixture=False,
                observed_char=".",
                seq_char=None,
                seq_idx=None,
                token_idx=None,
            )
            continue

        if st == State.DELETION:
            # Biological deletion: omitted from s
            position_calls[p] = PositionCall(
                ref_pos=p,
                state=State.DELETION,
                raw_val=raw_v,
                is_wildtype=False,
                is_mixture=False,
                observed_char="~",
                seq_char=None,
                seq_idx=None,
                token_idx=None,
            )
            continue

        # OBSERVED position: compute cumulative preceding omitted positions (deletions + internal unsequenced) and insertions i(P)
        omitted_P = sum(
            1
            for k in range(start_pos, p)
            if pos_states[k] in (State.DELETION, State.UNSEQUENCED)
        )
        i_P = ins_len_at_69 if (gene == "RT" and p >= 70 and 69 >= start_pos) else 0

        # Exact formula:
        calc_seq_idx = (p - start_pos) - omitted_P + i_P
        calc_token_idx = calc_seq_idx + 1  # Accounting for BOS at Token 0

        char_for_seq = pos_char_map[p]
        actual_seq_idx = len(seq_chars)
        seq_chars.append(char_for_seq)

        # Sanity check: actual_seq_idx must match calc_seq_idx
        assert actual_seq_idx == calc_seq_idx, (
            f"Coordinate math mismatch at pos {p}: actual {actual_seq_idx} vs calc {calc_seq_idx}"
        )

        position_calls[p] = PositionCall(
            ref_pos=p,
            state=State.OBSERVED,
            raw_val=raw_v,
            is_wildtype=is_wt_map[p],
            is_mixture=is_mixture_map.get(p, False),
            mixture_alleles=mixture_alleles_map.get(p, ""),
            observed_char=ref_aa if is_wt_map[p] else (mixture_alleles_map.get(p, char_for_seq)),
            seq_char=char_for_seq,
            seq_idx=actual_seq_idx,
            token_idx=calc_token_idx,
        )

        # If this is codon 69 with an insertion, append inserted residues immediately
        if gene == "RT" and p == 69 and ins_len_at_69 > 0:
            ins_token_indices = []
            for ins_c in ins_seq_at_69:
                curr_ins_seq_idx = len(seq_chars)
                seq_chars.append(ins_c)
                ins_token_indices.append(curr_ins_seq_idx + 1)
                
            insertion_rec = InsertionRecord(
                ref_pos=69,
                base_aa=base_aa_69,
                ins_seq=ins_seq_at_69,
                ins_token_indices=ins_token_indices,
            )

    esm2_sequence = "".join(seq_chars)

    # 5. Compute unambiguous dual hashes
    # Biological profile preserves exact calls without lossy 'X' collapse
    canonical_calls = []
    for p in range(1, ref_len + 1):
        call = position_calls[p]
        if call.state == State.DELETION:
            call_str = "~"
        elif call.state == State.UNSEQUENCED:
            call_str = "."
        elif call.is_wildtype:
            call_str = "-"
        elif call.is_mixture:
            call_str = call.mixture_alleles
        else:
            call_str = call.observed_char
        canonical_calls.append((p, call_str))

    ins_tuple = ()
    if insertion_rec is not None:
        ins_tuple = (69, insertion_rec.base_aa, insertion_rec.ins_seq)

    canonical_bio_profile = (gene, start_pos, end_pos, tuple(canonical_calls), ins_tuple)
    bio_hash = hashlib.sha256(repr(canonical_bio_profile).encode("utf-8")).hexdigest()
    esm2_hash = hashlib.sha256(esm2_sequence.encode("utf-8")).hexdigest()

    validation_errors = []
    if parsing_error:
        validation_errors.append(parsing_error)

    isolate = PreprocessedIsolate(
        seq_id=seq_id,
        gene=gene,
        raw_row=row,
        start_pos=start_pos,
        end_pos=end_pos,
        esm2_sequence=esm2_sequence,
        position_calls=position_calls,
        insertion=insertion_rec,
        biological_profile_hash=bio_hash,
        esm2_input_seq_hash=esm2_hash,
        has_mixture=has_mixture,
        has_deletion=has_deletion,
        has_insertion=(insertion_rec is not None),
        has_n_term_truncation=has_n_term,
        has_c_term_truncation=has_c_term,
        internal_unsequenced_count=internal_unseq_count,
        validation_errors=validation_errors,
    )

    return isolate


def validate_isolate_mapping(isolate: PreprocessedIsolate) -> List[str]:
    """
    Execute the four strict mapping assertions on an isolate:
    1. Residue Character Invariant
    2. Deletion Adjacency Invariant
    3. Insertion String Invariant
    4. Token Length & Boundary Invariant
    """
    errors: List[str] = list(isolate.validation_errors)
    s = isolate.esm2_sequence
    calls = isolate.position_calls
    gene = isolate.gene
    ref_len = CANONICAL_LENGTHS[gene]
    ref_seq = HXB2_REFERENCES[gene]

    # Invariant 4: Token Length & Boundary Invariant
    omitted_total = sum(
        1
        for p in range(isolate.start_pos, isolate.end_pos + 1)
        if calls[p].state in (State.DELETION, State.UNSEQUENCED)
    )
    i_total = len(isolate.insertion.ins_seq) if isolate.insertion else 0
    expected_len = (isolate.end_pos - isolate.start_pos + 1) - omitted_total + i_total
    if len(s) != expected_len:
        errors.append(f"Length mismatch: len(s)={len(s)} != expected={expected_len}")

    # Invariant 1: Residue Character Invariant
    for p in range(isolate.start_pos, isolate.end_pos + 1):
        call = calls[p]
        if call.state == State.OBSERVED:
            if call.seq_idx is None or call.token_idx is None:
                errors.append(f"Pos {p} OBSERVED but seq_idx/token_idx is None")
                continue
            if call.seq_idx >= len(s):
                errors.append(f"Pos {p} seq_idx {call.seq_idx} >= len(s) {len(s)}")
                continue
            
            char_in_s = s[call.seq_idx]
            if call.is_mixture:
                if char_in_s != "X":
                    errors.append(f"Pos {p} mixture expected 'X', found {char_in_s!r}")
            elif call.is_wildtype:
                expected_ref = ref_seq[p - 1]
                if char_in_s != expected_ref:
                    errors.append(f"Pos {p} wildtype expected {expected_ref!r}, found {char_in_s!r}")
            else:
                expected_char = call.observed_char
                if char_in_s != expected_char:
                    errors.append(f"Pos {p} mutant expected {expected_char!r}, found {char_in_s!r}")
        elif call.state in (State.DELETION, State.UNSEQUENCED):
            if call.seq_idx is not None or call.token_idx is not None:
                errors.append(f"Pos {p} {call.state.value} must have None indices, got token_idx={call.token_idx}")

    # Invariant 2: Deletion / Internal Gap Adjacency Invariant
    for p in range(isolate.start_pos, isolate.end_pos):
        if calls[p].state in (State.DELETION, State.UNSEQUENCED) and calls[p + 1].state == State.OBSERVED:
            # Find closest preceding observed position
            prev_obs = [k for k in range(isolate.start_pos, p) if calls[k].state == State.OBSERVED]
            if prev_obs:
                last_p = max(prev_obs)
                # If no insertion between them, seq_idx must be strictly adjacent
                if not (gene == "RT" and last_p == 69 and isolate.insertion):
                    if calls[p + 1].seq_idx != calls[last_p].seq_idx + 1:
                        errors.append(
                            f"Deletion gap mismatch: Pos {last_p} seq_idx {calls[last_p].seq_idx} "
                            f"not adjacent to Pos {p+1} seq_idx {calls[p+1].seq_idx}"
                        )

    # Invariant 3: Insertion String Invariant
    if isolate.insertion is not None:
        ins = isolate.insertion
        t69 = calls[69].token_idx
        if t69 is not None:
            # Characters immediately following codon 69 in s
            ins_start_idx = calls[69].seq_idx + 1
            ins_end_idx = ins_start_idx + len(ins.ins_seq)
            actual_ins_str = s[ins_start_idx:ins_end_idx]
            if actual_ins_str != ins.ins_seq:
                errors.append(f"Insertion sequence mismatch: actual {actual_ins_str!r} != expected {ins.ins_seq!r}")

    return errors


class DisjointSet:
    """Disjoint Set Union (DSU) with path compression and union by rank."""
    def __init__(self):
        self.parent: Dict[str, str] = {}
        self.rank: Dict[str, int] = {}

    def find(self, item: str) -> str:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0
            return item
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, item1: str, item2: str) -> None:
        root1 = self.find(item1)
        root2 = self.find(item2)
        if root1 != root2:
            if self.rank[root1] < self.rank[root2]:
                self.parent[root1] = root2
            elif self.rank[root1] > self.rank[root2]:
                self.parent[root2] = root1
            else:
                self.parent[root2] = root1
                self.rank[root1] += 1


def compute_connected_components(
    isolates: List[PreprocessedIsolate]
) -> Tuple[List[int], Dict[int, Dict[str, Any]]]:
    """
    Compute transitive connected components grouping records that share
    EITHER biological_profile_hash OR esm2_input_seq_hash.

    Returns:
        cluster_assignments: List of integer cluster IDs aligned with isolates
        cluster_metadata: Dictionary of cluster summary statistics
    """
    dsu = DisjointSet()

    for iso in isolates:
        bio_node = f"bio:{iso.biological_profile_hash}"
        esm2_node = f"esm2:{iso.esm2_input_seq_hash}"
        dsu.union(bio_node, esm2_node)

    # Map root representations to contiguous integer IDs
    root_to_id: Dict[str, int] = {}
    cluster_assignments: List[int] = []

    for iso in isolates:
        bio_node = f"bio:{iso.biological_profile_hash}"
        root = dsu.find(bio_node)
        if root not in root_to_id:
            root_to_id[root] = len(root_to_id)
        cluster_assignments.append(root_to_id[root])

    # Compute metadata
    cluster_meta: Dict[int, Dict[str, Any]] = {}
    for c_id, iso in zip(cluster_assignments, isolates):
        if c_id not in cluster_meta:
            cluster_meta[c_id] = {
                "size": 0,
                "bio_hashes": set(),
                "esm2_hashes": set(),
                "seq_ids": set(),
            }
        cluster_meta[c_id]["size"] += 1
        cluster_meta[c_id]["bio_hashes"].add(iso.biological_profile_hash)
        cluster_meta[c_id]["esm2_hashes"].add(iso.esm2_input_seq_hash)
        cluster_meta[c_id]["seq_ids"].add(iso.seq_id)

    # Convert sets to counts for serialization
    serializable_meta = {
        c_id: {
            "size": data["size"],
            "num_bio_profiles": len(data["bio_hashes"]),
            "num_esm2_sequences": len(data["esm2_hashes"]),
            "num_seq_ids": len(data["seq_ids"]),
        }
        for c_id, data in cluster_meta.items()
    }

    return cluster_assignments, serializable_meta


def deduplicate_tdf_records(
    rows: List[Dict[str, str]]
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    """
    Deduplicate raw TDF records to strictly one record per unique SeqID.
    Verifies that duplicate TDF fold-change values and binary labels
    are 100% identical before collapsing them.
    """
    # 1. Filter rows with valid numeric TDF values
    valid_rows = []
    for r in rows:
        val = str(r.get("TDF", "")).strip()
        try:
            fc = float(val)
            if math.isfinite(fc):
                valid_rows.append((r, fc))
        except ValueError:
            continue

    # 2. Group by SeqID
    grouped: Dict[str, List[Tuple[Dict[str, str], float]]] = {}
    for r, fc in valid_rows:
        sid = str(r.get("SeqID", "unknown"))
        grouped.setdefault(sid, []).append((r, fc))

    deduplicated_rows: List[Dict[str, str]] = []
    audit_logs: List[Dict[str, Any]] = []

    for sid, group in grouped.items():
        fcs = [fc for _, fc in group]
        labels = [1 if fc >= 1.5 else 0 for fc in fcs]

        # Verification: All duplicate TDF values must be identical
        is_identical_fc = (len(set(fcs)) == 1)
        is_identical_label = (len(set(labels)) == 1)

        if not is_identical_fc:
            raise ValueError(
                f"FATAL: Duplicate SeqID {sid} has conflicting TDF fold-changes: {fcs}"
            )
        if not is_identical_label:
            raise ValueError(
                f"FATAL: Duplicate SeqID {sid} has conflicting binary labels: {labels}"
            )

        if len(group) > 1:
            audit_logs.append({
                "SeqID": sid,
                "num_duplicate_rows": len(group),
                "tdf_fold_change": fcs[0],
                "binary_label_1_5x": labels[0],
                "verified_identical": True,
            })

        # Retain the first canonical record
        deduplicated_rows.append(group[0][0])

    return deduplicated_rows, audit_logs
