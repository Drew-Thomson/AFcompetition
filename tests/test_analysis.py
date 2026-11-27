import json
import os
import subprocess
import sys
import time
from unittest.mock import MagicMock

import pytest
from Bio.PDB import PDBParser

from af_competition import (
    _setup_colabfold_run,
    analyze_binding,
    cache_msas_from_run,
    calculate_interface_distance,
    check_early_stop,
    extract_model_id,
    optimize_threshold,
    process_ensemble,
    run_reference_screen,
    terminate_colabfold_process,
)


@pytest.fixture
def mock_pdb_file(tmp_path):
    # Create a minimal PDB file for testing
    # Chain A: Target (Residue 1 and 2)
    # Chain B: Ligand 1 (close to Residue 1)
    # Chain C: Ligand 2 (far from Residue 1 and 2)

    pdb_content = (
        "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 10.00           C  \n"
        "ATOM      2  CB  ALA A   1      10.500  10.500  10.500  1.00 10.00           C  \n"  # Sidechain
        "ATOM      3  CA  ALA A   2      12.000  12.000  12.000  1.00 10.00           C  \n"
        "ATOM      4  CA  GLY B   1      11.000  11.000  11.000  1.00 10.00           C  \n"  # close to A:1 CB
        "ATOM      5  CA  GLY C   1      50.000  50.000  50.000  1.00 10.00           C  \n"  # > 40A from A
    )
    pdb_path = os.path.join(tmp_path, "mock_complex.pdb")
    with open(pdb_path, "w") as f:
        f.write(pdb_content)

    return pdb_path


def test_analyze_binding(mock_pdb_file):
    target_residues = [1]
    result = analyze_binding(mock_pdb_file, target_residues, "G", "G", distance_threshold=10.0)

    assert result["lig1_bound"] is True
    assert result["lig2_bound"] is False
    assert result["dist_lig1"] < 2.0
    assert result["dist_lig2"] > 35.0


def test_missing_chain_returns_inf(mock_pdb_file):
    target_residues = [1]

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", mock_pdb_file)

    dist = calculate_interface_distance(structure, target_residues, "D")
    assert dist == float("inf")


def test_analyze_binding_excludes_unbound_competitor_from_mean_plddt(tmp_path):
    pdb_content = (
        "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 92.00           C  \n"
        "ATOM      2  CB  ALA A   1      10.500  10.500  10.500  1.00 92.00           C  \n"
        "ATOM      3  CA  GLY B   1      11.000  11.000  11.000  1.00 88.00           C  \n"
        "ATOM      4  CA  GLY C   1      50.000  50.000  50.000  1.00 40.00           C  \n"
    )
    pdb_path = tmp_path / "complex_unrelaxed_rank_001_alphafold2_multimer_v3_model_2_seed_123.pdb"
    pdb_path.write_text(pdb_content)

    score_path = tmp_path / "complex_scores_rank_001_alphafold2_multimer_v3_model_2_seed_123.json"
    score_path.write_text(json.dumps({"ptm": 0.82, "iptm": 0.77}))

    result = analyze_binding(str(pdb_path), [1], "G", "G", distance_threshold=5.0)

    assert result["model_id"] == "model_2_seed_123"
    assert result["plddt_target"] == pytest.approx(92.0)
    assert result["plddt_lig1"] == pytest.approx(88.0)
    assert result["plddt_lig2"] == pytest.approx(40.0)
    assert result["plddt_active_lig"] == pytest.approx(88.0)
    # Mean over Target (2 atoms @ 92) + active Lig1 (1 atom @ 88) -> 90.67, not penalized by Lig2 @ 40
    assert result["mean_plddt"] == pytest.approx((92.0 * 2 + 88.0) / 3)
    assert result["complex_plddt"] == pytest.approx((92.0 * 2 + 88.0 + 40.0) / 4)
    assert result["ptm"] == pytest.approx(0.82)
    assert result["iptm"] == pytest.approx(0.77)


def test_extract_model_id_distinguishes_models_and_ranks():
    unranked = "complex_unrelaxed_alphafold2_multimer_v3_model_3_seed_99.pdb"
    ranked = "complex_unrelaxed_rank_004_alphafold2_multimer_v3_model_3_seed_99.pdb"
    other_model = "complex_unrelaxed_rank_001_alphafold2_multimer_v3_model_5_seed_99.pdb"

    assert extract_model_id(unranked) == "model_3_seed_99"
    assert extract_model_id(ranked) == "model_3_seed_99"
    assert extract_model_id(other_model) == "model_5_seed_99"


def test_setup_colabfold_run_defaults_and_no_templates(tmp_path):
    cmd, out_dir, _ = _setup_colabfold_run(
        target_seq="ACDE",
        lig1_seq="FG",
        lig2_seq="HI",
        base_output_dir=str(tmp_path),
        run_name="screen",
        use_msa_cache=False,
    )

    assert os.path.isdir(out_dir)
    assert "--num-seeds" in cmd and cmd[cmd.index("--num-seeds") + 1] == "4"
    assert "--num-models" in cmd and cmd[cmd.index("--num-models") + 1] == "5"
    assert "--num-recycle" in cmd and cmd[cmd.index("--num-recycle") + 1] == "10"
    assert "--use-dropout" in cmd
    assert "--templates" not in cmd
    assert "--custom-template-path" not in cmd


def test_msa_caching_round_trip_and_partial_hit(tmp_path, monkeypatch):
    # Simulate completed Match 1 run with target='ACDE', lig1='FG', lig2='HI'
    match1_dir = tmp_path / "match1"
    match1_dir.mkdir()
    complex_a3m = "\n".join(
        [
            "#4,2,2\t1,1,1",
            ">101\t102\t103",
            "ACDEFGHI",
            ">101",
            "ACDE----",
            ">UniRef_target_hit",
            "ACaaDE----",
            ">102",
            "----FG--",
            ">UniRef_lig1_hit",
            "----YG--",
            ">103",
            "------HI",
            "",
        ]
    )
    (match1_dir / "complex.a3m").write_text(complex_a3m)

    cache_dir = tmp_path / ".msa_cache"
    assert cache_msas_from_run(str(match1_dir), "ACDE", "FG", "HI", str(cache_dir))

    # Match 2 introduces a new challenger 'KLM', keeping target 'ACDE' and champion 'FG'.
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        fasta_in = cmd[1]
        out_msa_dir = cmd[2]
        content = open(fasta_in).read()
        assert "ACDE" not in content
        assert "FG" not in content
        assert "KLM" in content
        with open(os.path.join(out_msa_dir, "seq_0.a3m"), "w") as handle:
            handle.write("#3\t1\n>101\nKLM\n>UniRef_lig3_hit\nKVM\n")
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    cmd, match2_dir, _ = _setup_colabfold_run(
        target_seq="ACDE",
        lig1_seq="FG",
        lig2_seq="KLM",
        base_output_dir=str(tmp_path),
        run_name="match2",
        use_msa_cache=True,
    )

    assert len(calls) == 1
    assert "--msa-only" in calls[0]
    assert cmd[1].endswith("input.a3m")

    assembled = open(os.path.join(match2_dir, "input.a3m")).read().splitlines()
    assert assembled[0] == "#4,2,3\t1,1,1"
    assert assembled[2] == "ACDEFGKLM"
    assert "ACaaDE-----" in assembled
    assert "----YG---" in assembled
    assert "------KVM" in assembled


def test_optimize_threshold_includes_max_bound():
    results = [
        {"pdb_file": "a.pdb", "dist_lig1": 7.9, "dist_lig2": 12.0},
        {"pdb_file": "b.pdb", "dist_lig1": 12.0, "dist_lig2": 7.9},
    ]
    opt = optimize_threshold(results, min_thresh=2.0, max_thresh=8.0, step=0.25)
    assert opt["optimal_threshold"] == 8.0
    assert opt["max_discrimination"] == 2


def test_single_sequence_ligands_precomputes_target_only(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        fasta_in = cmd[1]
        out_msa_dir = cmd[2]
        content = open(fasta_in).read()
        assert "ACDE" in content
        assert "FG" not in content
        assert "HI" not in content
        with open(os.path.join(out_msa_dir, "seq_0.a3m"), "w") as handle:
            handle.write("#4\t1\n>101\nACDE\n>UniRef_target_hit\nACaaDE\n")
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    cmd1, out_dir1, _ = _setup_colabfold_run(
        target_seq="ACDE",
        lig1_seq="FG",
        lig2_seq="HI",
        base_output_dir=str(tmp_path),
        run_name="run1",
        use_msa_cache=True,
        single_sequence_ligands=True,
    )

    assert len(calls) == 1
    assert "--msa-only" in calls[0]
    assert "--pair-mode" in calls[0] and calls[0][calls[0].index("--pair-mode") + 1] == "unpaired"
    assert cmd1[1].endswith("input.a3m")

    assembled = open(os.path.join(out_dir1, "input.a3m")).read().splitlines()
    assert assembled[0] == "#4,2,2\t1,1,1"
    assert assembled[2] == "ACDEFGHI"
    assert "ACaaDE----" in assembled
    assert "----FG--" in assembled
    assert "------HI" in assembled

    # Second run with new ligands should make zero MSA server calls
    cmd2, out_dir2, _ = _setup_colabfold_run(
        target_seq="ACDE",
        lig1_seq="KLM",
        lig2_seq="NPQ",
        base_output_dir=str(tmp_path),
        run_name="run2",
        use_msa_cache=True,
        single_sequence_ligands=True,
    )
    assert len(calls) == 1
    assert cmd2[1].endswith("input.a3m")
    assembled2 = open(os.path.join(out_dir2, "input.a3m")).read().splitlines()
    assert assembled2[0] == "#4,3,3\t1,1,1"
    assert "ACaaDE------" in assembled2


def test_setup_colabfold_run_jax_cache_and_flags(tmp_path):
    cmd, _, env = _setup_colabfold_run(
        target_seq="ACDE",
        lig1_seq="FG",
        lig2_seq="HI",
        base_output_dir=str(tmp_path / "My Results"),
        run_name="screen",
        use_msa_cache=False,
        random_seed=42,
        recycle_early_stop_tolerance=0.5,
        pair_mode="unpaired",
        max_msa="256:512",
        use_jax_cache=True,
    )

    expected_jax_cache = os.path.abspath(str(tmp_path / "My Results" / ".jax_cache"))
    assert env["JAX_COMPILATION_CACHE_DIR"] == expected_jax_cache
    assert env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] == "0"
    assert os.path.isdir(expected_jax_cache)
    assert cmd[cmd.index("--random-seed") + 1] == "42"
    assert cmd[cmd.index("--recycle-early-stop-tolerance") + 1] == "0.5"
    assert cmd[cmd.index("--pair-mode") + 1] == "unpaired"
    assert cmd[cmd.index("--max-msa") + 1] == "256:512"


def test_process_ensemble_deduplicates_and_prefers_ranked(tmp_path):
    pdb_content = (
        "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 90.00           C  \n"
        "ATOM      2  CA  GLY B   1      11.000  11.000  11.000  1.00 90.00           C  \n"
        "ATOM      3  CA  GLY C   1      50.000  50.000  50.000  1.00 90.00           C  \n"
    )
    unranked = tmp_path / "cand_000_unrelaxed_alphafold2_multimer_v3_model_1_seed_1.pdb"
    ranked = tmp_path / "cand_000_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_1.pdb"
    other = tmp_path / "cand_001_unrelaxed_rank_001_alphafold2_multimer_v3_model_1_seed_1.pdb"
    unranked.write_text(pdb_content)
    ranked.write_text(pdb_content)
    other.write_text(pdb_content)

    results = process_ensemble(str(tmp_path), [1], "G", "G", pdb_prefix="cand_000")
    assert len(results) == 1
    assert results[0]["pdb_file"] == ranked.name


def test_optimize_threshold_plateau_midpoint_and_empty():
    empty_opt = optimize_threshold([], min_thresh=2.0, max_thresh=8.0, step=0.5)
    assert empty_opt["max_discrimination"] == 0
    assert empty_opt["stats"]["lig1_wins"] == 0

    # Maximal discrimination (1) holds across [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
    results = [{"pdb_file": "a.pdb", "dist_lig1": 3.0, "dist_lig2": 7.0}]
    opt = optimize_threshold(results, min_thresh=2.0, max_thresh=8.0, step=0.5)
    assert opt["max_discrimination"] == 1
    assert opt["optimal_threshold"] == 5.5


def test_check_early_stop_fixed_threshold():
    # 20 expected models -> majority is 11
    wins_11 = [{"dist_lig1": 3.5, "dist_lig2": 9.0} for _ in range(11)]
    should_stop, c1, c2 = check_early_stop(wins_11, total_models_expected=20, fixed_threshold=4.5)
    assert should_stop is True
    assert (c1, c2) == (11, 0)

    # Ambiguous both-bound models should not trigger early stop
    ambiguous = wins_11[:10] + [{"dist_lig1": 3.5, "dist_lig2": 3.8} for _ in range(5)]
    should_stop2, c1_2, c2_2 = check_early_stop(
        ambiguous, total_models_expected=20, fixed_threshold=4.5
    )
    assert should_stop2 is False
    assert (c1_2, c2_2) == (10, 0)


def test_terminate_colabfold_process_kills_process_group(tmp_path):
    child_pid_file = tmp_path / "child.pid"
    script = (
        "import subprocess, sys, time; "
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        f"open({str(child_pid_file)!r}, 'w').write(str(c.pid)); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        start_new_session=True,
    )
    deadline = time.time() + 5.0
    while not child_pid_file.exists() and time.time() < deadline:
        time.sleep(0.05)
    assert child_pid_file.exists()
    child_pid = int(child_pid_file.read_text().strip())

    terminate_colabfold_process(proc, timeout=2.0)
    assert proc.poll() is not None

    # Allow OS a brief moment to reap the killed child process
    reap_deadline = time.time() + 2.0
    child_alive = True
    while time.time() < reap_deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.05)
        except ProcessLookupError:
            child_alive = False
            break
    assert not child_alive


def test_ca_mean_plddt_unweighted_by_sidechain_atoms(tmp_path):
    pdb_content = (
        "ATOM      1  CA  TRP A   1      10.000  10.000  10.000  1.00 60.00           C  \n"
        "ATOM      2  CB  TRP A   1      10.500  10.500  10.500  1.00 60.00           C  \n"
        "ATOM      3  CG  TRP A   1      11.000  11.000  11.000  1.00 60.00           C  \n"
        "ATOM      4  CD1 TRP A   1      11.500  11.500  11.500  1.00 60.00           C  \n"
        "ATOM      5  CD2 TRP A   1      12.000  12.000  12.000  1.00 60.00           C  \n"
        "ATOM      6  NE1 TRP A   1      12.500  12.500  12.500  1.00 60.00           N  \n"
        "ATOM      7  CE2 TRP A   1      13.000  13.000  13.000  1.00 60.00           C  \n"
        "ATOM      8  CE3 TRP A   1      13.500  13.500  13.500  1.00 60.00           C  \n"
        "ATOM      9  CZ2 TRP A   1      14.000  14.000  14.000  1.00 60.00           C  \n"
        "ATOM     10  CZ3 TRP A   1      14.500  14.500  14.500  1.00 60.00           C  \n"
        "ATOM     11  CA  GLY B   1      11.000  11.000  11.000  1.00 90.00           C  \n"
        "ATOM     12  CA  GLY C   1      50.000  50.000  50.000  1.00 40.00           C  \n"
    )
    pdb_path = tmp_path / "model.pdb"
    pdb_path.write_text(pdb_content)

    result = analyze_binding(str(pdb_path), [1], "G", "G")
    assert result["mean_plddt"] == pytest.approx((10 * 60.0 + 90.0) / 11)
    assert result["ca_mean_plddt"] == pytest.approx((60.0 + 90.0) / 2)


def test_run_reference_screen_single_batch_invocation(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if "--msa-only" in cmd:
            out_msa_dir = cmd[2]
            with open(os.path.join(out_msa_dir, "seq_0.a3m"), "w") as handle:
                handle.write("#4\t1\n>101\nACDE\n>UniRef_hit\nACaaDE\n")
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    out_dir, prefix_map = run_reference_screen(
        target_seq="ACDE",
        reference_seq="FG",
        candidate_seqs=["HI", "KL", "MN"],
        base_output_dir=str(tmp_path),
        run_name="batch_screen",
        stream_output=False,
    )

    # 1 --msa-only call for target + 1 single colabfold_batch call for all 3 candidates
    assert len(calls) == 2
    batch_cmd = calls[1]
    assert batch_cmd[0] == "colabfold_batch"
    assert batch_cmd[1] == os.path.join(out_dir, "inputs")
    assert prefix_map == {0: "cand_000", 1: "cand_001", 2: "cand_002"}
    for prefix in prefix_map.values():
        assert os.path.isfile(os.path.join(out_dir, "inputs", f"{prefix}.a3m"))
