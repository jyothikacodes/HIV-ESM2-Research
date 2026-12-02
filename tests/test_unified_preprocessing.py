"""
Unit test suite for unified sequence preprocessing and coordinate mapping.

Tests all 11 required validation cases:
1. N-terminal truncation.
2. Terminal unsequenced positions (both N- and C-terminal).
3. Biological deletions ('~').
4. Single-residue and two-residue T69 insertions.
5. Mixture conversion to 'X' and metadata preservation.
6. Conflicting insertion notation (P69 vs CompMutList).
7. Duplicate TDF record detection and identical-value verification.
8. Identical biological profiles sharing profile hash.
9. Distinct biological profiles collapsing to identical ESM-2 sequences.
10. Transitive connected-component cross-validation grouping.
11. BOS/EOS indexing and sequence-length consistency.
"""

import sys
import unittest
from pathlib import Path

# Add repo root and src/preprocessing to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src" / "preprocessing"))

from unified_preprocessing import (
    HXB2_PROTEASE,
    HXB2_RT_FULL,
    CANONICAL_LENGTHS,
    State,
    PositionCall,
    InsertionRecord,
    PreprocessedIsolate,
    canonicalize_mixture,
    parse_t69_insertion,
    reconstruct_and_map_isolate,
    validate_isolate_mapping,
    compute_connected_components,
    deduplicate_tdf_records,
)


class TestUnifiedPreprocessing(unittest.TestCase):

    def test_01_n_terminal_truncation(self):
        """Test natural fragment reconstruction for N-terminal primer truncation."""
        row = {"SeqID": "test_n_term", "CompMutList": ""}
        # First 37 positions are unsequenced ('.')
        for i in range(1, 38):
            row[f"P{i}"] = "."
        for i in range(38, 241):
            row[f"P{i}"] = "-"

        iso = reconstruct_and_map_isolate(row, gene="RT")
        self.assertEqual(iso.start_pos, 38)
        self.assertEqual(iso.end_pos, 240)
        self.assertTrue(iso.has_n_term_truncation)
        self.assertFalse(iso.has_c_term_truncation)
        
        # Positions 1..37 must be UNSEQUENCED and have None indices
        for p in range(1, 38):
            self.assertEqual(iso.position_calls[p].state, State.UNSEQUENCED)
            self.assertIsNone(iso.position_calls[p].token_idx)
            self.assertIsNone(iso.position_calls[p].seq_idx)

        # Position 38 is the first sequenced residue
        self.assertEqual(iso.position_calls[38].state, State.OBSERVED)
        self.assertEqual(iso.position_calls[38].seq_idx, 0)
        self.assertEqual(iso.position_calls[38].token_idx, 1)  # Token 0 is BOS
        self.assertEqual(iso.esm2_sequence[0], HXB2_RT_FULL[37])

        # Validate invariants
        errors = validate_isolate_mapping(iso)
        self.assertEqual(errors, [])

    def test_02_terminal_unsequenced_both_ends(self):
        """Test sequence with both N-terminal and C-terminal primer truncations."""
        row = {"SeqID": "test_both_term", "CompMutList": ""}
        # PR: P1..P3 are '.', P90..P99 are '.'
        for i in range(1, 4):
            row[f"P{i}"] = "."
        for i in range(4, 90):
            row[f"P{i}"] = "-"
        for i in range(90, 100):
            row[f"P{i}"] = "."

        iso = reconstruct_and_map_isolate(row, gene="PR")
        self.assertEqual(iso.start_pos, 4)
        self.assertEqual(iso.end_pos, 89)
        self.assertTrue(iso.has_n_term_truncation)
        self.assertTrue(iso.has_c_term_truncation)
        self.assertEqual(len(iso.esm2_sequence), 89 - 4 + 1)

        errors = validate_isolate_mapping(iso)
        self.assertEqual(errors, [])

    def test_03_biological_deletions(self):
        """Test biological deletion ('~') handling and coordinate shift."""
        row = {"SeqID": "test_del", "CompMutList": "K70del"}
        for i in range(1, 241):
            row[f"P{i}"] = "-"
        row["P70"] = "~"  # Deletion of codon 70

        iso = reconstruct_and_map_isolate(row, gene="RT")
        self.assertTrue(iso.has_deletion)
        self.assertEqual(iso.position_calls[70].state, State.DELETION)
        self.assertIsNone(iso.position_calls[70].token_idx)

        # Codon 69 is at token 69 (seq index 68)
        self.assertEqual(iso.position_calls[69].token_idx, 69)
        self.assertEqual(iso.position_calls[69].seq_idx, 68)

        # Codon 71 shifts by -1 to token 70 (seq index 69)
        self.assertEqual(iso.position_calls[71].token_idx, 70)
        self.assertEqual(iso.position_calls[71].seq_idx, 69)

        # Flanking residues 69 and 71 are adjacent in sequence
        self.assertEqual(iso.position_calls[71].seq_idx, iso.position_calls[69].seq_idx + 1)
        self.assertEqual(len(iso.esm2_sequence), 239)

        errors = validate_isolate_mapping(iso)
        self.assertEqual(errors, [])

    def test_04_t69_insertions_single_and_two_residues(self):
        """Test T69 insertions for both two-residue ('SA') and single-residue ('T')."""
        # 1. Two-residue insertion: T69S_SA
        row2 = {"SeqID": "test_ins2", "CompMutList": "T69S_SA", "P69": "S#"}
        for i in range(1, 241):
            if i != 69:
                row2[f"P{i}"] = "-"

        iso2 = reconstruct_and_map_isolate(row2, gene="RT")
        self.assertTrue(iso2.has_insertion)
        self.assertIsNotNone(iso2.insertion)
        self.assertEqual(iso2.insertion.base_aa, "S")
        self.assertEqual(iso2.insertion.ins_seq, "SA")
        self.assertEqual(iso2.position_calls[69].token_idx, 69)
        self.assertEqual(iso2.insertion.ins_token_indices, [70, 71])
        self.assertEqual(iso2.position_calls[70].token_idx, 72)
        self.assertEqual(iso2.position_calls[71].token_idx, 73)
        self.assertEqual(iso2.position_calls[215].token_idx, 217)
        self.assertEqual(len(iso2.esm2_sequence), 242)

        errors2 = validate_isolate_mapping(iso2)
        self.assertEqual(errors2, [])

        # 2. Single-residue insertion: T69T_T
        row1 = {"SeqID": "test_ins1", "CompMutList": "T69T_T", "P69": "T#"}
        for i in range(1, 241):
            if i != 69:
                row1[f"P{i}"] = "-"

        iso1 = reconstruct_and_map_isolate(row1, gene="RT")
        self.assertTrue(iso1.has_insertion)
        self.assertEqual(iso1.insertion.ins_seq, "T")
        self.assertEqual(iso1.position_calls[69].token_idx, 69)
        self.assertEqual(iso1.insertion.ins_token_indices, [70])
        self.assertEqual(iso1.position_calls[70].token_idx, 71)
        self.assertEqual(len(iso1.esm2_sequence), 241)

        errors1 = validate_isolate_mapping(iso1)
        self.assertEqual(errors1, [])

    def test_05_mixture_conversion_and_metadata_preservation(self):
        """Test mixture conversion to 'X' and preservation of original alleles."""
        row = {"SeqID": "test_mix", "CompMutList": ""}
        for i in range(1, 100):
            row[f"P{i}"] = "-"
        row["P41"] = "RK"  # Mixture of Arg and Lys

        iso = reconstruct_and_map_isolate(row, gene="PR")
        self.assertTrue(iso.has_mixture)
        call41 = iso.position_calls[41]
        self.assertTrue(call41.is_mixture)
        self.assertEqual(call41.mixture_alleles, "KR")  # Canonicalized alphabetical
        self.assertEqual(call41.seq_char, "X")
        self.assertEqual(iso.esm2_sequence[call41.seq_idx], "X")
        self.assertEqual(len(iso.esm2_sequence), 99)  # Must be exactly 1 token!

        errors = validate_isolate_mapping(iso)
        self.assertEqual(errors, [])

    def test_06_conflicting_insertion_notation(self):
        """Test detection and error flagging when P69 contradicts CompMutList."""
        # P69 has '#' but CompMutList lacks an insertion
        row = {"SeqID": "test_conflict", "CompMutList": "M184V", "P69": "S#"}
        for i in range(1, 241):
            if i != 69:
                row[f"P{i}"] = "-"

        iso = reconstruct_and_map_isolate(row, gene="RT")
        self.assertTrue(len(iso.validation_errors) > 0)
        self.assertIn("P69 contains '#'", iso.validation_errors[0])

    def test_07_duplicate_tdf_records(self):
        """Test TDF deduplication logic, verifying identical values and collapsing."""
        raw_rows = [
            {"SeqID": "1001", "TDF": "2.3", "3TC": "4.7"},
            {"SeqID": "1001", "TDF": "2.3", "3TC": "7.0"},  # duplicate SeqID with identical TDF
            {"SeqID": "1002", "TDF": "0.8", "3TC": "1.0"},
            {"SeqID": "1003", "TDF": "NA", "3TC": "1.0"},   # missing TDF
        ]
        deduped, audit_logs = deduplicate_tdf_records(raw_rows)
        self.assertEqual(len(deduped), 2)  # 1001 and 1002
        self.assertEqual(len(audit_logs), 1)
        self.assertEqual(audit_logs[0]["SeqID"], "1001")
        self.assertEqual(audit_logs[0]["num_duplicate_rows"], 2)
        self.assertTrue(audit_logs[0]["verified_identical"])

        # Conflicting duplicate should raise ValueError
        bad_rows = [
            {"SeqID": "2001", "TDF": "1.0"},
            {"SeqID": "2001", "TDF": "2.5"},  # Conflicting fold change!
        ]
        with self.assertRaises(ValueError):
            deduplicate_tdf_records(bad_rows)

    def test_08_identical_biological_profiles(self):
        """Test that identical biological profiles receive the exact same profile hash."""
        row_a = {"SeqID": "A", "CompMutList": "M184V"}
        row_b = {"SeqID": "B", "CompMutList": "M184V"}
        for i in range(1, 241):
            row_a[f"P{i}"] = "-"
            row_b[f"P{i}"] = "-"
        row_a["P184"] = "V"
        row_b["P184"] = "V"

        iso_a = reconstruct_and_map_isolate(row_a, gene="RT")
        iso_b = reconstruct_and_map_isolate(row_b, gene="RT")
        self.assertEqual(iso_a.biological_profile_hash, iso_b.biological_profile_hash)
        self.assertEqual(iso_a.esm2_input_seq_hash, iso_b.esm2_input_seq_hash)

    def test_09_distinct_profiles_collapsing_to_identical_esm2(self):
        """Test that distinct quasispecies mixtures produce different profile hashes but identical ESM-2 hashes."""
        row_1 = {"SeqID": "iso_1", "CompMutList": ""}
        row_2 = {"SeqID": "iso_2", "CompMutList": ""}
        for i in range(1, 100):
            row_1[f"P{i}"] = "-"
            row_2[f"P{i}"] = "-"
        row_1["P41"] = "RK"  # Mixture 1: Arg and Lys
        row_2["P41"] = "RQ"  # Mixture 2: Arg and Gln

        iso_1 = reconstruct_and_map_isolate(row_1, gene="PR")
        iso_2 = reconstruct_and_map_isolate(row_2, gene="PR")

        # Biological profile hashes MUST be distinct
        self.assertNotEqual(iso_1.biological_profile_hash, iso_2.biological_profile_hash)

        # ESM-2 sequences both have 'X' at position 41, so their ESM-2 hashes are identical
        self.assertEqual(iso_1.esm2_sequence, iso_2.esm2_sequence)
        self.assertEqual(iso_1.esm2_input_seq_hash, iso_2.esm2_input_seq_hash)

    def test_10_transitive_connected_components(self):
        """Test transitive connected-component grouping across biological and ESM-2 identities."""
        # Isolate A and B share biological profile hash
        # Isolate B and C share ESM-2 hash
        # Transitive grouping must assign A, B, and C to the EXACT SAME cluster ID
        row_a = {"SeqID": "A", "CompMutList": ""}
        row_b = {"SeqID": "B", "CompMutList": ""}
        row_c = {"SeqID": "C", "CompMutList": ""}
        for i in range(1, 100):
            row_a[f"P{i}"] = "-"
            row_b[f"P{i}"] = "-"
            row_c[f"P{i}"] = "-"
        row_a["P41"] = "RK"
        row_b["P41"] = "KR"  # Same biological profile as A (both canonicalize to 'KR')
        row_c["P41"] = "RQ"  # Different biological profile, but collapses to 'X' in ESM-2

        iso_a = reconstruct_and_map_isolate(row_a, gene="PR")
        iso_b = reconstruct_and_map_isolate(row_b, gene="PR")
        iso_c = reconstruct_and_map_isolate(row_c, gene="PR")

        # Independent isolate D with completely different sequence
        row_d = {"SeqID": "D", "CompMutList": "D30N"}
        for i in range(1, 100):
            row_d[f"P{i}"] = "-"
        row_d["P30"] = "N"
        iso_d = reconstruct_and_map_isolate(row_d, gene="PR")

        isolates = [iso_a, iso_b, iso_c, iso_d]
        clusters, meta = compute_connected_components(isolates)

        # A, B, and C must share the identical cluster ID
        self.assertEqual(clusters[0], clusters[1])
        self.assertEqual(clusters[1], clusters[2])

        # D must be in a different cluster
        self.assertNotEqual(clusters[0], clusters[3])
        self.assertEqual(len(meta), 2)  # Exactly 2 clusters

    def test_11_bos_eos_and_sequence_length_consistency(self):
        """Test token indexing consistency accounting for BOS (Token 0) and EOS (Token L+1)."""
        row = {"SeqID": "test_bos_eos", "CompMutList": "M184V"}
        for i in range(1, 241):
            row[f"P{i}"] = "-"
        row["P184"] = "V"

        iso = reconstruct_and_map_isolate(row, gene="RT")
        L = len(iso.esm2_sequence)
        self.assertEqual(L, 240)

        # First residue (codon 1) has seq_idx=0, token_idx=1
        self.assertEqual(iso.position_calls[1].seq_idx, 0)
        self.assertEqual(iso.position_calls[1].token_idx, 1)

        # Last residue (codon 240) has seq_idx=239, token_idx=240
        self.assertEqual(iso.position_calls[240].seq_idx, 239)
        self.assertEqual(iso.position_calls[240].token_idx, 240)

        # EOS is at token index L + 1 = 241
        eos_token_idx = L + 1
        self.assertEqual(eos_token_idx, 241)

    def test_12_internal_unsequenced_position(self):
        """Test internal '.' unsequenced position handling and coordinate shift."""
        row = {"SeqID": "test_internal_unseq", "CompMutList": ""}
        for i in range(1, 100):
            row[f"P{i}"] = "-"
        row["P50"] = "."  # Internal unsequenced position

        iso = reconstruct_and_map_isolate(row, gene="PR")
        self.assertEqual(iso.start_pos, 1)
        self.assertEqual(iso.end_pos, 99)
        self.assertEqual(iso.internal_unsequenced_count, 1)
        self.assertEqual(iso.position_calls[50].state, State.UNSEQUENCED)
        self.assertIsNone(iso.position_calls[50].seq_idx)
        self.assertIsNone(iso.position_calls[50].token_idx)

        # Position 49 is at seq_idx=48, token_idx=49; Position 51 shifts to seq_idx=49, token_idx=50
        self.assertEqual(iso.position_calls[49].seq_idx, 48)
        self.assertEqual(iso.position_calls[51].seq_idx, 49)
        self.assertEqual(iso.position_calls[51].token_idx, 50)
        self.assertEqual(len(iso.esm2_sequence), 98)

        errors = validate_isolate_mapping(iso)
        self.assertEqual(errors, [])

    def test_13_tdf_non_finite_values_filtered(self):
        """Test that NaN/Inf TDF strings are filtered out rather than treated as valid numeric FC."""
        rows = [
            {"SeqID": "3001", "TDF": "nan"},
            {"SeqID": "3002", "TDF": "inf"},
            {"SeqID": "3003", "TDF": "-inf"},
            {"SeqID": "3004", "TDF": "1.6"},
        ]
        deduped, audit_logs = deduplicate_tdf_records(rows)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["SeqID"], "3004")
        self.assertEqual(audit_logs, [])

    def test_14_non_alphabetic_tokens_documented_behavior(self):
        """Verify backward-compatible behavior on non-alphabetic mixture tokens (e.g. Q*, *E, K.)."""
        row = {"SeqID": "test_non_alpha", "CompMutList": ""}
        for i in range(1, 241):
            row[f"P{i}"] = "-"
        row["P10"] = "Q*"
        row["P20"] = "*E"
        row["P30"] = "K."

        iso = reconstruct_and_map_isolate(row, gene="RT")
        self.assertEqual(iso.position_calls[10].seq_char, "Q")
        self.assertFalse(iso.position_calls[10].is_mixture)
        self.assertEqual(iso.position_calls[20].seq_char, "X")
        self.assertFalse(iso.position_calls[20].is_mixture)
        self.assertEqual(iso.position_calls[30].seq_char, "K")
        self.assertFalse(iso.position_calls[30].is_mixture)
        self.assertEqual(validate_isolate_mapping(iso), [])


if __name__ == "__main__":
    unittest.main()
