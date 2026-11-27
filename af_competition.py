import hashlib
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional, TextIO

import numpy as np
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import PPBuilder
from scipy.spatial.distance import cdist


def _seq_cache_key(seq: str) -> str:
    """Return a deterministic short hash key for an amino acid sequence."""
    return hashlib.sha256(seq.strip().encode("utf-8")).hexdigest()[:16]


def _parse_chain_a3m_blocks(a3m_path: str, expected_seqs: list[str]) -> dict[int, list[str]]:
    """
    Parse unpaired per-chain MSA blocks from a ColabFold `.a3m` file.

    Args:
        a3m_path: Path to a ColabFold `complex.a3m` or single-chain `.a3m` file.
        expected_seqs: Ordered chain sequences `[target, lig1, lig2]` or `[single]`.

    Returns:
        Mapping from 0-based chain index to unpadded A3M lines (`>header` and sequence lines).
    """
    with open(a3m_path, "r", encoding="utf-8") as handle:
        content = handle.read().replace("\x00", "")
    raw_lines = [line.rstrip("\r\n") for line in content.splitlines() if line.strip()]

    if not raw_lines:
        return {}

    chain_lengths = [len(s) for s in expected_seqs]
    start_idx = 0
    if raw_lines[0].startswith("#"):
        header_lens = raw_lines[0][1:].split("\t")[0]
        parsed_lens = [int(x) for x in header_lens.split(",") if x.strip()]
        if parsed_lens:
            chain_lengths = parsed_lens
        start_idx = 1

    # Skip the top combined query header (>101\t102\t103) and concatenated query sequence.
    if start_idx + 1 < len(raw_lines) and raw_lines[start_idx].startswith(">101\t"):
        start_idx += 2

    num_chains = len(chain_lengths)
    chain_tags = {f">{101 + idx}": idx for idx in range(num_chains)}
    per_chain_lines: dict[int, list[str]] = {}
    current_chain: Optional[int] = None
    in_paired_block = True

    for line in raw_lines[start_idx:]:
        if line in chain_tags:
            current_chain = chain_tags[line]
            in_paired_block = False
            per_chain_lines.setdefault(current_chain, []).append(line)
            continue

        if in_paired_block or current_chain is None:
            continue

        if line.startswith(">"):
            per_chain_lines[current_chain].append(line)
            continue

        left_pad = sum(chain_lengths[:current_chain])
        right_pad = sum(chain_lengths[current_chain + 1 :])
        end_slice = len(line) - right_pad if right_pad > 0 else len(line)
        if end_slice > left_pad:
            per_chain_lines[current_chain].append(line[left_pad:end_slice])

    return per_chain_lines


def cache_msas_from_run(
    output_dir: str,
    target_seq: str,
    lig1_seq: str,
    lig2_seq: str,
    cache_dir: str,
) -> bool:
    """
    Cache both the full complex `.a3m` and unpadded per-chain MSAs from a ColabFold run.

    Args:
        output_dir: Directory containing ColabFold outputs (`complex.a3m` or `input.a3m`).
        target_seq: Target chain amino acid sequence.
        lig1_seq: Ligand 1 amino acid sequence.
        lig2_seq: Ligand 2 amino acid sequence.
        cache_dir: Directory where cached `.a3m` files are stored.

    Returns:
        True if at least one MSA file was cached, False otherwise.
    """
    a3m_candidates = [
        os.path.join(output_dir, "complex.a3m"),
        os.path.join(output_dir, "input.a3m"),
    ]
    a3m_path = next((p for p in a3m_candidates if os.path.isfile(p) and os.path.getsize(p) > 0), None)
    if a3m_path is None:
        return False

    os.makedirs(cache_dir, exist_ok=True)
    seqs = [target_seq, lig1_seq, lig2_seq]
    complex_key = _seq_cache_key(":".join(seqs))
    shutil.copy2(a3m_path, os.path.join(cache_dir, f"complex_{complex_key}.a3m"))

    per_chain = _parse_chain_a3m_blocks(a3m_path, seqs)
    for idx, seq in enumerate(seqs):
        lines = per_chain.get(idx)
        if lines:
            chain_file = os.path.join(cache_dir, f"chain_{_seq_cache_key(seq)}.a3m")
            with open(chain_file, "w", encoding="utf-8") as handle:
                handle.write("\n".join(lines) + "\n")

    return True


def _write_multimer_a3m(
    seqs: list[str],
    per_chain_lines: list[list[str]],
    dest_a3m_path: str,
) -> None:
    """
    Write a ColabFold multimer `.a3m` file from per-chain unpadded A3M line lists.

    Args:
        seqs: Ordered chain sequences `[target, lig1, lig2]`.
        per_chain_lines: Unpadded A3M lines (`>header` and sequence lines) per chain.
        dest_a3m_path: Destination `.a3m` path.
    """
    lengths = [len(seq) for seq in seqs]
    out_lines = [
        f"#{','.join(str(x) for x in lengths)}\t1,1,1",
        ">101\t102\t103",
        "".join(seqs),
    ]

    for idx, lines in enumerate(per_chain_lines):
        left_pad = "-" * sum(lengths[:idx])
        right_pad = "-" * sum(lengths[idx + 1 :])
        chain_tag = f">{101 + idx}"
        for line in lines:
            if line.startswith(">101") or line.startswith(">102") or line.startswith(">103"):
                out_lines.append(chain_tag)
            elif line.startswith(">"):
                out_lines.append(line)
            else:
                out_lines.append(f"{left_pad}{line}{right_pad}")

    with open(dest_a3m_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(out_lines) + "\n")


def _assemble_complex_a3m(
    target_seq: str,
    lig1_seq: str,
    lig2_seq: str,
    cache_dir: str,
    dest_a3m_path: str,
) -> bool:
    """
    Assemble a multimer `.a3m` input from cached complex or per-chain `.a3m` files.

    Args:
        target_seq: Target chain amino acid sequence.
        lig1_seq: Ligand 1 amino acid sequence.
        lig2_seq: Ligand 2 amino acid sequence.
        cache_dir: Directory containing cached `.a3m` files.
        dest_a3m_path: Output `.a3m` path for `colabfold_batch`.

    Returns:
        True if a cached `.a3m` was assembled at `dest_a3m_path`, False on cache miss.
    """
    seqs = [target_seq, lig1_seq, lig2_seq]
    complex_key = _seq_cache_key(":".join(seqs))
    cached_complex = os.path.join(cache_dir, f"complex_{complex_key}.a3m")
    if os.path.isfile(cached_complex) and os.path.getsize(cached_complex) > 0:
        shutil.copy2(cached_complex, dest_a3m_path)
        return True

    chain_files = [os.path.join(cache_dir, f"chain_{_seq_cache_key(seq)}.a3m") for seq in seqs]
    if not all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in chain_files):
        return False

    per_chain_lines: list[list[str]] = []
    for chain_file in chain_files:
        with open(chain_file, "r", encoding="utf-8") as handle:
            per_chain_lines.append([line.rstrip("\r\n") for line in handle if line.strip()])

    _write_multimer_a3m(seqs, per_chain_lines, dest_a3m_path)
    return True


def _assemble_target_msa_with_single_seq_ligands(
    target_seq: str,
    lig1_seq: str,
    lig2_seq: str,
    cache_dir: str,
    dest_a3m_path: str,
) -> bool:
    """
    Assemble a multimer `.a3m` using the cached target MSA and single-sequence ligands.

    Args:
        target_seq: Target chain amino acid sequence.
        lig1_seq: Ligand 1 amino acid sequence.
        lig2_seq: Ligand 2 amino acid sequence.
        cache_dir: Directory containing cached `.a3m` files.
        dest_a3m_path: Output `.a3m` path for `colabfold_batch`.

    Returns:
        True if the target MSA existed and `dest_a3m_path` was written, else False.
    """
    target_file = os.path.join(cache_dir, f"chain_{_seq_cache_key(target_seq)}.a3m")
    if not (os.path.isfile(target_file) and os.path.getsize(target_file) > 0):
        return False

    with open(target_file, "r", encoding="utf-8") as handle:
        target_lines = [line.rstrip("\r\n") for line in handle if line.strip()]
    if not target_lines:
        return False

    per_chain_lines = [
        target_lines,
        [">102", lig1_seq],
        [">103", lig2_seq],
    ]
    _write_multimer_a3m([target_seq, lig1_seq, lig2_seq], per_chain_lines, dest_a3m_path)
    return True


def _fetch_missing_chain_msas(
    seqs: list[str],
    cache_dir: str,
    env: dict[str, str],
    pair_mode: str = "unpaired",
    fetch_when_cold: bool = False,
) -> None:
    """
    Fetch and cache single-chain MSAs via `colabfold_batch --msa-only`.

    When `fetch_when_cold` is False, pre-fetches only when at least one chain is
    already cached so a cold multimer FASTA run can query all chains together.
    Silently falls back if `--msa-only` is unavailable or fails.

    Args:
        seqs: List of amino acid sequences to check/fetch.
        cache_dir: Directory where `chain_<hash>.a3m` files are stored.
        env: Process environment mapping for `colabfold_batch`.
        pair_mode: MSA pairing mode passed to `--pair-mode`.
        fetch_when_cold: If True, fetch missing chains even if zero chains are cached.
    """
    unique_seqs = list(dict.fromkeys(seqs))
    cached_flags = [
        os.path.isfile(os.path.join(cache_dir, f"chain_{_seq_cache_key(s)}.a3m"))
        and os.path.getsize(os.path.join(cache_dir, f"chain_{_seq_cache_key(s)}.a3m")) > 0
        for s in unique_seqs
    ]
    if all(cached_flags):
        return
    if not fetch_when_cold and not any(cached_flags):
        return

    missing_seqs = [s for s, is_cached in zip(unique_seqs, cached_flags) if not is_cached]
    os.makedirs(cache_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmp_dir:
        fasta_path = os.path.join(tmp_dir, "missing.fasta")
        msa_out_dir = os.path.join(tmp_dir, "msa_out")
        os.makedirs(msa_out_dir, exist_ok=True)
        with open(fasta_path, "w", encoding="utf-8") as handle:
            for idx, seq in enumerate(missing_seqs):
                handle.write(f">seq_{idx}\n{seq}\n")

        cmd = ["colabfold_batch", fasta_path, msa_out_dir, "--msa-only", "--pair-mode", pair_mode]
        try:
            subprocess.run(
                cmd,
                shell=False,
                check=True,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (subprocess.CalledProcessError, OSError):
            return

        for idx, seq in enumerate(missing_seqs):
            a3m_file = os.path.join(msa_out_dir, f"seq_{idx}.a3m")
            if os.path.isfile(a3m_file) and os.path.getsize(a3m_file) > 0:
                per_chain = _parse_chain_a3m_blocks(a3m_file, [seq])
                lines = per_chain.get(0)
                if lines:
                    dest = os.path.join(cache_dir, f"chain_{_seq_cache_key(seq)}.a3m")
                    with open(dest, "w", encoding="utf-8") as handle:
                        handle.write("\n".join(lines) + "\n")


def precompute_target_msa(
    target_seq: str,
    cache_dir: str,
    pair_mode: str = "unpaired",
) -> Optional[str]:
    """
    Precompute and cache the target protein MSA via `colabfold_batch --msa-only`.

    Args:
        target_seq: Target protein amino acid sequence.
        cache_dir: Directory where cached `.a3m` files are stored.
        pair_mode: MSA pairing mode for `colabfold_batch`.

    Returns:
        Path to the cached target `.a3m` file, or None if MSA generation failed.
    """
    norm_seq = target_seq.strip()
    chain_file = os.path.join(cache_dir, f"chain_{_seq_cache_key(norm_seq)}.a3m")
    if os.path.isfile(chain_file) and os.path.getsize(chain_file) > 0:
        return chain_file

    env = os.environ.copy()
    env.pop("MPLBACKEND", None)
    _fetch_missing_chain_msas(
        [norm_seq],
        cache_dir,
        env,
        pair_mode=pair_mode,
        fetch_when_cold=True,
    )
    if os.path.isfile(chain_file) and os.path.getsize(chain_file) > 0:
        return chain_file
    return None


def _next_output_dir(base_output_dir: str, run_name: str) -> str:
    """Create and return a non-colliding output subdirectory under `base_output_dir`."""
    actual_output_dir = os.path.join(base_output_dir, run_name)
    counter = 1
    while os.path.exists(actual_output_dir) and os.listdir(actual_output_dir):
        actual_output_dir = os.path.join(base_output_dir, f"{run_name}_{counter}")
        counter += 1
    os.makedirs(actual_output_dir, exist_ok=True)
    return actual_output_dir


def _build_colabfold_env(
    base_output_dir: str,
    use_jax_cache: bool = True,
    jax_cache_dir: Optional[str] = None,
) -> dict[str, str]:
    """Build subprocess environment with optional persistent JAX compilation caching."""
    env = os.environ.copy()
    env.pop("MPLBACKEND", None)
    if use_jax_cache:
        resolved_jax_cache = jax_cache_dir or os.path.join(base_output_dir, ".jax_cache")
        os.makedirs(resolved_jax_cache, exist_ok=True)
        env["JAX_COMPILATION_CACHE_DIR"] = os.path.abspath(resolved_jax_cache)
        env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"] = "0"
    return env


def _build_colabfold_cmd(
    input_path: str,
    output_dir: str,
    num_seeds: int,
    num_recycles: int,
    num_models: int,
    random_seed: Optional[int],
    recycle_early_stop_tolerance: Optional[float],
    pair_mode: Optional[str],
    max_msa: Optional[str],
    extra_args: Optional[list[str]],
) -> list[str]:
    """Construct the `colabfold_batch` argument list."""
    seed_val = random.randint(1, 999999) if random_seed is None else random_seed
    cmd = [
        "colabfold_batch",
        input_path,
        output_dir,
        "--random-seed",
        str(seed_val),
        "--num-seeds",
        str(num_seeds),
        "--num-models",
        str(num_models),
        "--use-dropout",
        "--num-recycle",
        str(num_recycles),
    ]
    if recycle_early_stop_tolerance is not None:
        cmd.extend(["--recycle-early-stop-tolerance", str(recycle_early_stop_tolerance)])
    if pair_mode is not None and not input_path.endswith(".a3m"):
        cmd.extend(["--pair-mode", pair_mode])
    if max_msa is not None:
        cmd.extend(["--max-msa", max_msa])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def _setup_colabfold_run(
    target_seq: str,
    lig1_seq: str,
    lig2_seq: str,
    base_output_dir: str,
    run_name: str,
    num_seeds: int = 4,
    num_recycles: int = 10,
    num_models: int = 5,
    use_msa_cache: bool = True,
    msa_cache_dir: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    random_seed: Optional[int] = 42,
    recycle_early_stop_tolerance: Optional[float] = 0.5,
    pair_mode: Optional[str] = None,
    max_msa: Optional[str] = None,
    single_sequence_ligands: bool = False,
    use_jax_cache: bool = True,
    jax_cache_dir: Optional[str] = None,
) -> tuple[list[str], str, dict[str, str]]:
    """
    Prepare output directory, input sequence/MSA file, and `colabfold_batch` command.

    Defaults use 4 seeds x 5 models (20 predictions) with a 10-recycle cap,
    deterministic seeding, persistent JAX caching, and automated `.a3m` MSA caching
    without altering template settings.

    Args:
        target_seq: Target protein sequence.
        lig1_seq: Ligand 1 peptide/protein sequence.
        lig2_seq: Ligand 2 peptide/protein sequence.
        base_output_dir: Parent directory for run outputs and caches.
        run_name: Subdirectory prefix for this run.
        num_seeds: Number of random seeds per model.
        num_recycles: Maximum number of recycles.
        num_models: Number of AlphaFold model parameter sets (1-5).
        use_msa_cache: Whether to reuse/pre-fetch `.a3m` alignments.
        msa_cache_dir: Optional override for the MSA cache directory.
        extra_args: Optional extra CLI flags appended to `colabfold_batch`.
        random_seed: Starting seed for reproducibility (random if None).
        recycle_early_stop_tolerance: Convergence tolerance for early recycle stop.
        pair_mode: Optional `--pair-mode` passed when running from FASTA.
        max_msa: Optional `--max-msa` depth string (e.g. `"256:512"`).
        single_sequence_ligands: If True, pre-fetch only target MSA and supply
            ligands as single sequences without querying MMseqs2 for ligands.
        use_jax_cache: Enable persistent XLA compilation cache across runs.
        jax_cache_dir: Optional override for `JAX_COMPILATION_CACHE_DIR`.

    Returns:
        Tuple `(cmd, actual_output_dir, env)`.
    """
    actual_output_dir = _next_output_dir(base_output_dir, run_name)
    env = _build_colabfold_env(
        base_output_dir=base_output_dir,
        use_jax_cache=use_jax_cache,
        jax_cache_dir=jax_cache_dir,
    )

    fasta_path = os.path.join(actual_output_dir, "input.fasta")
    complex_seq = f"{target_seq}:{lig1_seq}:{lig2_seq}"
    with open(fasta_path, "w", encoding="utf-8") as f:
        f.write(f">complex\n{complex_seq}\n")

    input_path = fasta_path
    if use_msa_cache:
        resolved_cache_dir = msa_cache_dir or os.path.join(base_output_dir, ".msa_cache")
        a3m_input_path = os.path.join(actual_output_dir, "input.a3m")
        if _assemble_complex_a3m(target_seq, lig1_seq, lig2_seq, resolved_cache_dir, a3m_input_path):
            input_path = a3m_input_path
        elif single_sequence_ligands:
            _fetch_missing_chain_msas(
                [target_seq],
                resolved_cache_dir,
                env,
                pair_mode=pair_mode or "unpaired",
                fetch_when_cold=True,
            )
            if _assemble_target_msa_with_single_seq_ligands(
                target_seq, lig1_seq, lig2_seq, resolved_cache_dir, a3m_input_path
            ):
                input_path = a3m_input_path
        else:
            _fetch_missing_chain_msas(
                [target_seq, lig1_seq, lig2_seq],
                resolved_cache_dir,
                env,
                pair_mode=pair_mode or "unpaired",
                fetch_when_cold=False,
            )
            if _assemble_complex_a3m(
                target_seq, lig1_seq, lig2_seq, resolved_cache_dir, a3m_input_path
            ):
                input_path = a3m_input_path

    cmd = _build_colabfold_cmd(
        input_path=input_path,
        output_dir=actual_output_dir,
        num_seeds=num_seeds,
        num_recycles=num_recycles,
        num_models=num_models,
        random_seed=random_seed,
        recycle_early_stop_tolerance=recycle_early_stop_tolerance,
        pair_mode=pair_mode,
        max_msa=max_msa,
        extra_args=extra_args,
    )
    return cmd, actual_output_dir, env


def _execute_colabfold_cmd(
    cmd: list[str],
    env: dict[str, str],
    log_path: str,
    stream_output: bool = True,
) -> None:
    """Execute `cmd`, writing output to `log_path` and optionally streaming to stdout."""
    with open(log_path, "w", encoding="utf-8") as log_file:
        try:
            if stream_output:
                proc = subprocess.Popen(
                    cmd,
                    shell=False,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                assert proc.stdout is not None
                for line in proc.stdout:
                    log_file.write(line)
                    sys.stdout.write(line)
                    sys.stdout.flush()
                returncode = proc.wait()
                if returncode != 0:
                    raise subprocess.CalledProcessError(returncode, cmd)
            else:
                subprocess.run(
                    cmd,
                    shell=False,
                    check=True,
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
        except subprocess.CalledProcessError:
            print(f"ColabFold execution failed. Command run was:\n{' '.join(cmd)}")
            print(f"Check {log_path} for detailed error output.")
            raise


def run_colabfold(
    target_seq: str,
    lig1_seq: str,
    lig2_seq: str,
    base_output_dir: str,
    run_name: str = "competition",
    num_seeds: int = 4,
    num_recycles: int = 10,
    num_models: int = 5,
    use_msa_cache: bool = True,
    msa_cache_dir: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    random_seed: Optional[int] = 42,
    recycle_early_stop_tolerance: Optional[float] = 0.5,
    pair_mode: Optional[str] = None,
    max_msa: Optional[str] = None,
    single_sequence_ligands: bool = False,
    use_jax_cache: bool = True,
    jax_cache_dir: Optional[str] = None,
    stream_output: bool = True,
) -> str:
    """
    Run `colabfold_batch` synchronously and cache generated MSAs on success.

    Returns:
        Path to the directory containing generated predictions.
    """
    cmd, actual_output_dir, env = _setup_colabfold_run(
        target_seq=target_seq,
        lig1_seq=lig1_seq,
        lig2_seq=lig2_seq,
        base_output_dir=base_output_dir,
        run_name=run_name,
        num_seeds=num_seeds,
        num_recycles=num_recycles,
        num_models=num_models,
        use_msa_cache=use_msa_cache,
        msa_cache_dir=msa_cache_dir,
        extra_args=extra_args,
        random_seed=random_seed,
        recycle_early_stop_tolerance=recycle_early_stop_tolerance,
        pair_mode=pair_mode,
        max_msa=max_msa,
        single_sequence_ligands=single_sequence_ligands,
        use_jax_cache=use_jax_cache,
        jax_cache_dir=jax_cache_dir,
    )

    log_path = os.path.join(actual_output_dir, "colabfold.log")
    _execute_colabfold_cmd(cmd, env, log_path, stream_output=stream_output)

    if use_msa_cache:
        resolved_cache_dir = msa_cache_dir or os.path.join(base_output_dir, ".msa_cache")
        cache_msas_from_run(actual_output_dir, target_seq, lig1_seq, lig2_seq, resolved_cache_dir)

    return actual_output_dir


def run_colabfold_async(
    target_seq: str,
    lig1_seq: str,
    lig2_seq: str,
    base_output_dir: str,
    run_name: str = "competition",
    num_seeds: int = 4,
    num_recycles: int = 10,
    num_models: int = 5,
    use_msa_cache: bool = True,
    msa_cache_dir: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    random_seed: Optional[int] = 42,
    recycle_early_stop_tolerance: Optional[float] = 0.5,
    pair_mode: Optional[str] = None,
    max_msa: Optional[str] = None,
    single_sequence_ligands: bool = False,
    use_jax_cache: bool = True,
    jax_cache_dir: Optional[str] = None,
) -> tuple[subprocess.Popen, str, TextIO]:
    """
    Launch `colabfold_batch` asynchronously in its own process session.

    Returns:
        Tuple `(process, output_dir, log_file)`.
    """
    cmd, actual_output_dir, env = _setup_colabfold_run(
        target_seq=target_seq,
        lig1_seq=lig1_seq,
        lig2_seq=lig2_seq,
        base_output_dir=base_output_dir,
        run_name=run_name,
        num_seeds=num_seeds,
        num_recycles=num_recycles,
        num_models=num_models,
        use_msa_cache=use_msa_cache,
        msa_cache_dir=msa_cache_dir,
        extra_args=extra_args,
        random_seed=random_seed,
        recycle_early_stop_tolerance=recycle_early_stop_tolerance,
        pair_mode=pair_mode,
        max_msa=max_msa,
        single_sequence_ligands=single_sequence_ligands,
        use_jax_cache=use_jax_cache,
        jax_cache_dir=jax_cache_dir,
    )

    log_path = os.path.join(actual_output_dir, "colabfold.log")
    log_file = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        cmd,
        shell=False,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, actual_output_dir, log_file


def terminate_colabfold_process(process: subprocess.Popen, timeout: float = 10.0) -> None:
    """
    Terminate a running ColabFold process and its entire process group cleanly.

    Args:
        process: Active `subprocess.Popen` handle launched with `start_new_session=True`.
        timeout: Seconds to wait after SIGTERM before escalating to SIGKILL.
    """
    if process.poll() is not None:
        return

    try:
        pgid = os.getpgid(process.pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            process.terminate()
        except OSError:
            return

    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            pgid = os.getpgid(process.pid)
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                process.kill()
            except OSError:
                return
        process.wait()


def run_reference_screen(
    target_seq: str,
    reference_seq: str,
    candidate_seqs: list[str],
    base_output_dir: str,
    run_name: str = "reference_screen",
    num_seeds: int = 4,
    num_recycles: int = 10,
    num_models: int = 5,
    random_seed: Optional[int] = 42,
    recycle_early_stop_tolerance: Optional[float] = 0.5,
    pair_mode: str = "unpaired",
    max_msa: Optional[str] = None,
    use_msa_cache: bool = True,
    msa_cache_dir: Optional[str] = None,
    single_sequence_ligands: bool = True,
    use_jax_cache: bool = True,
    jax_cache_dir: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    stream_output: bool = True,
) -> tuple[str, dict[int, str]]:
    """
    Screen all candidates against a shared reference ligand in one `colabfold_batch` call.

    Running all pairs from a single input directory avoids repeating JAX/XLA
    compilation for each candidate.

    Args:
        target_seq: Target protein sequence.
        reference_seq: Reference competitor ligand sequence.
        candidate_seqs: List of candidate ligand sequences to compete against `reference_seq`.
        base_output_dir: Parent output directory.
        run_name: Subdirectory name for batch output.
        num_seeds: Number of random seeds per model.
        num_recycles: Maximum number of recycles.
        num_models: Number of AlphaFold model parameter sets (1-5).
        random_seed: Starting random seed (random if None).
        recycle_early_stop_tolerance: Convergence tolerance for early recycle stop.
        pair_mode: MSA pairing mode for FASTA / `--msa-only` calls.
        max_msa: Optional `--max-msa` depth string.
        use_msa_cache: Reuse/pre-fetch `.a3m` alignments.
        msa_cache_dir: Optional override for MSA cache directory.
        single_sequence_ligands: Supply ligands as single sequences using only target MSA.
        use_jax_cache: Enable persistent XLA compilation cache.
        jax_cache_dir: Optional override for `JAX_COMPILATION_CACHE_DIR`.
        extra_args: Optional extra CLI flags appended to `colabfold_batch`.
        stream_output: Stream ColabFold logs to stdout as well as `colabfold.log`.

    Returns:
        Tuple `(output_dir, prefix_map)` where `prefix_map[idx]` is the PDB prefix
        (e.g. `"cand_000"`) for `candidate_seqs[idx]`.
    """
    actual_output_dir = _next_output_dir(base_output_dir, run_name)
    inputs_dir = os.path.join(actual_output_dir, "inputs")
    os.makedirs(inputs_dir, exist_ok=True)
    env = _build_colabfold_env(
        base_output_dir=base_output_dir,
        use_jax_cache=use_jax_cache,
        jax_cache_dir=jax_cache_dir,
    )

    resolved_cache_dir = msa_cache_dir or os.path.join(base_output_dir, ".msa_cache")
    if use_msa_cache:
        seqs_to_fetch = (
            [target_seq] if single_sequence_ligands else [target_seq, reference_seq, *candidate_seqs]
        )
        _fetch_missing_chain_msas(
            seqs_to_fetch,
            resolved_cache_dir,
            env,
            pair_mode=pair_mode,
            fetch_when_cold=True,
        )

    prefix_map: dict[int, str] = {}
    wrote_fasta = False
    for idx, cand_seq in enumerate(candidate_seqs):
        prefix = f"cand_{idx:03d}"
        prefix_map[idx] = prefix
        a3m_path = os.path.join(inputs_dir, f"{prefix}.a3m")
        assembled = False
        if use_msa_cache:
            if _assemble_complex_a3m(target_seq, reference_seq, cand_seq, resolved_cache_dir, a3m_path):
                assembled = True
            elif single_sequence_ligands:
                assembled = _assemble_target_msa_with_single_seq_ligands(
                    target_seq, reference_seq, cand_seq, resolved_cache_dir, a3m_path
                )

        if not assembled:
            fasta_path = os.path.join(inputs_dir, f"{prefix}.fasta")
            with open(fasta_path, "w", encoding="utf-8") as handle:
                handle.write(f">{prefix}\n{target_seq}:{reference_seq}:{cand_seq}\n")
            wrote_fasta = True

    cmd = _build_colabfold_cmd(
        input_path=inputs_dir,
        output_dir=actual_output_dir,
        num_seeds=num_seeds,
        num_recycles=num_recycles,
        num_models=num_models,
        random_seed=random_seed,
        recycle_early_stop_tolerance=recycle_early_stop_tolerance,
        pair_mode=pair_mode if wrote_fasta else None,
        max_msa=max_msa,
        extra_args=extra_args,
    )
    log_path = os.path.join(actual_output_dir, "colabfold.log")
    _execute_colabfold_cmd(cmd, env, log_path, stream_output=stream_output)
    return actual_output_dir, prefix_map


def extract_model_id(pdb_filename: str) -> str:
    """
    Extract a stable `(model, seed)` identifier from a ColabFold PDB filename,
    ignoring `rank_NNN_` prefixes added when ColabFold finalizes a run.
    """
    match = re.search(r"(model_\d+_seed_\d+)", pdb_filename)
    if match:
        return match.group(1)
    seed_match = re.search(r"(seed_\d+)", pdb_filename)
    return seed_match.group(1) if seed_match else pdb_filename


def _mean_chain_plddt(chain: Any) -> Optional[float]:
    """Return mean B-factor (pLDDT) across all atoms of a Bio.PDB Chain, or None if empty."""
    b_factors = [atom.get_bfactor() for atom in chain.get_atoms()]
    return float(np.mean(b_factors)) if b_factors else None


def _chain_ca_bfactors(chain: Any) -> list[float]:
    """Return B-factors (pLDDT) for CA atoms in a Bio.PDB Chain."""
    return [float(residue["CA"].get_bfactor()) for residue in chain if "CA" in residue]


def _load_colabfold_scores(pdb_path: str) -> tuple[Optional[float], Optional[float]]:
    """Load `(ptm, iptm)` from the companion ColabFold `scores_*.json` file if present."""
    pdb_file = Path(pdb_path)
    candidates = [
        re.sub(r"_(?:un)?relaxed_", "_scores_", pdb_file.name),
        re.sub(r"_(?:un)?relaxed_rank_\d+_", "_scores_", pdb_file.name),
    ]
    for name in candidates:
        score_path = pdb_file.with_name(Path(name).with_suffix(".json").name)
        if score_path.is_file():
            try:
                with open(score_path, "r", encoding="utf-8") as handle:
                    data = json.load(handle)
                ptm = float(data["ptm"]) if "ptm" in data and data["ptm"] is not None else None
                iptm = float(data["iptm"]) if "iptm" in data and data["iptm"] is not None else None
                return ptm, iptm
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                return None, None
    return None, None


def calculate_interface_distance(
    structure: Any, target_residues: list[int], chain_id_ligand: str, top_n: int = 5
) -> float:
    """
    Calculates the average distance of the top N closest heavy-atom pairs
    between specified target residues' side chains (Chain A) and a ligand chain.
    Falls back to CA for Glycine or residues without side chain heavy atoms.
    """
    try:
        model = structure[0]
        chain_a = model["A"]
        chain_lig = model[chain_id_ligand]
    except KeyError:
        return float("inf")

    target_atoms = []
    backbone_atoms = {"N", "CA", "C", "O", "OXT"}

    for res_id in target_residues:
        if res_id in chain_a:
            residue = chain_a[res_id]
            res_sidechain_atoms = []
            for atom in residue:
                # Exclude hydrogens and backbone atoms to get side-chain heavy atoms
                if atom.element != "H" and atom.get_name() not in backbone_atoms:
                    res_sidechain_atoms.append(atom.get_coord())

            if not res_sidechain_atoms:
                # Fallback to CA if no side chain heavy atoms exist (e.g., Glycine)
                if "CA" in residue:
                    res_sidechain_atoms.append(residue["CA"].get_coord())

            target_atoms.extend(res_sidechain_atoms)

    if not target_atoms:
        return float("inf")

    lig_atoms = []
    for residue in chain_lig:
        for atom in residue:
            if atom.element != "H":
                lig_atoms.append(atom.get_coord())

    if not lig_atoms:
        return float("inf")

    target_coords = np.array(target_atoms)
    lig_coords = np.array(lig_atoms)

    # Calculate pairwise distances
    distances = cdist(target_coords, lig_coords)

    # Flatten the distances
    flat_distances = distances.flatten()

    # Take the average of the top_n shortest distances
    n_to_take = min(top_n, len(flat_distances))
    if n_to_take == 0:
        return float("inf")

    if n_to_take < len(flat_distances):
        top_distances = np.partition(flat_distances, n_to_take - 1)[:n_to_take]
    else:
        top_distances = flat_distances

    return float(np.mean(top_distances))


def analyze_binding(
    pdb_path: str,
    target_residues: list[int],
    lig1_seq: str,
    lig2_seq: str,
    distance_threshold: float = 10.0,
) -> dict[str, Any]:
    """
    Parse a PDB file and determine ligand binding and confidence metrics.

    `mean_plddt` averages B-factors over the target chain (`A`) and the closer
    (active) ligand chain so a displaced unbound competitor does not penalize valid
    single-bound complexes. `ca_mean_plddt` provides the residue-unbiased CA-only
    equivalent. The full 3-chain atom average is preserved as `complex_plddt`,
    alongside per-chain pLDDTs and companion `ptm`/`iptm` scores.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", pdb_path)

    all_b_factors = [atom.get_bfactor() for atom in structure.get_atoms()]
    complex_plddt = float(np.mean(all_b_factors)) if all_b_factors else 0.0

    ppb = PPBuilder()
    model = structure[0]

    chain_lig1 = "B"
    chain_lig2 = "C"
    assigned_lig1 = False
    assigned_lig2 = False

    for chain in model:
        chain_id = chain.get_id()
        if chain_id == "A":
            continue
        peptides = ppb.build_peptides(chain)
        if peptides:
            seq = str(peptides[0].get_sequence())
            if seq == lig1_seq and not assigned_lig1:
                chain_lig1 = chain_id
                assigned_lig1 = True
            elif seq == lig2_seq and not assigned_lig2:
                chain_lig2 = chain_id
                assigned_lig2 = True

    dist_lig1 = calculate_interface_distance(structure, target_residues, chain_lig1)
    dist_lig2 = calculate_interface_distance(structure, target_residues, chain_lig2)

    plddt_target = _mean_chain_plddt(model["A"]) if "A" in model else None
    plddt_lig1 = _mean_chain_plddt(model[chain_lig1]) if chain_lig1 in model else None
    plddt_lig2 = _mean_chain_plddt(model[chain_lig2]) if chain_lig2 in model else None

    active_chain = chain_lig1 if dist_lig1 <= dist_lig2 else chain_lig2
    plddt_active_lig = plddt_lig1 if dist_lig1 <= dist_lig2 else plddt_lig2

    if "A" in model and active_chain in model:
        bound_b_factors = [
            atom.get_bfactor()
            for chain_key in ("A", active_chain)
            for atom in model[chain_key].get_atoms()
        ]
        mean_plddt = float(np.mean(bound_b_factors)) if bound_b_factors else complex_plddt
        ca_b_factors = [
            bf
            for chain_key in ("A", active_chain)
            for bf in _chain_ca_bfactors(model[chain_key])
        ]
        ca_mean_plddt = float(np.mean(ca_b_factors)) if ca_b_factors else mean_plddt
    else:
        mean_plddt = complex_plddt
        ca_mean_plddt = complex_plddt

    ptm, iptm = _load_colabfold_scores(pdb_path)

    return {
        "pdb_file": os.path.basename(pdb_path),
        "model_id": extract_model_id(os.path.basename(pdb_path)),
        "dist_lig1": dist_lig1,
        "dist_lig2": dist_lig2,
        "lig1_bound": dist_lig1 < distance_threshold,
        "lig2_bound": dist_lig2 < distance_threshold,
        "mean_plddt": mean_plddt,
        "ca_mean_plddt": ca_mean_plddt,
        "complex_plddt": complex_plddt,
        "plddt_target": plddt_target,
        "plddt_lig1": plddt_lig1,
        "plddt_lig2": plddt_lig2,
        "plddt_active_lig": plddt_active_lig,
        "ptm": ptm,
        "iptm": iptm,
        "chain_lig1": chain_lig1,
        "chain_lig2": chain_lig2,
    }


def process_ensemble(
    output_dir: str,
    target_residues: list[int],
    lig1_seq: str,
    lig2_seq: str,
    distance_threshold: float = 10.0,
    pdb_prefix: Optional[str] = None,
) -> list[dict[str, Any]]:
    """
    Analyze an ensemble of PDB files in a directory, deduplicating by `model_id`.

    When both unranked and ranked PDBs exist for the same `(model, seed)`,
    the `_rank_` file is preferred.

    Args:
        output_dir: Directory containing ColabFold PDB files.
        target_residues: 1-indexed binding site residue numbers on Chain A.
        lig1_seq: Ligand 1 amino acid sequence.
        lig2_seq: Ligand 2 amino acid sequence.
        distance_threshold: Distance cutoff in Angstroms for `lig*_bound` flags.
        pdb_prefix: Optional filename prefix filter (e.g. `"cand_000"`).

    Returns:
        List of per-model binding analysis dictionaries sorted by filename.
    """
    pattern = f"{pdb_prefix}*.pdb" if pdb_prefix else "*.pdb"
    pdb_files = sorted(Path(output_dir).glob(pattern))

    selected_by_id: dict[str, Path] = {}
    for pdb in pdb_files:
        model_id = extract_model_id(pdb.name)
        existing = selected_by_id.get(model_id)
        if existing is None or ("_rank_" in pdb.name and "_rank_" not in existing.name):
            selected_by_id[model_id] = pdb

    results = []
    for pdb in selected_by_id.values():
        result = analyze_binding(str(pdb), target_residues, lig1_seq, lig2_seq, distance_threshold)
        results.append(result)

    return results


def optimize_threshold(
    results: list[dict[str, Any]],
    min_thresh: float = 5.0,
    max_thresh: float = 15.0,
    step: float = 0.5,
) -> dict[str, Any]:
    """
    Find the distance threshold maximizing singly bound states via vectorized scan.

    Uses the midpoint of the longest contiguous plateau achieving maximum
    discrimination when multiple thresholds tie.

    Args:
        results: List of per-model analysis dicts containing `dist_lig1` and `dist_lig2`.
        min_thresh: Minimum distance threshold in Angstroms.
        max_thresh: Maximum distance threshold in Angstroms.
        step: Grid spacing in Angstroms (must be positive).

    Returns:
        Dictionary with `optimal_threshold`, `max_discrimination`, and `stats`.
    """
    if step <= 0:
        raise ValueError("step must be positive")

    if not results:
        return {
            "optimal_threshold": round(min_thresh, 2),
            "max_discrimination": 0,
            "stats": {
                "lig1_wins": 0,
                "lig1_files": [],
                "lig1_results": [],
                "lig2_wins": 0,
                "lig2_files": [],
                "lig2_results": [],
                "both_bound": 0,
                "both_files": [],
                "both_results": [],
                "neither_bound": 0,
                "neither_files": [],
                "neither_results": [],
            },
        }

    n_steps = int(round((max_thresh - min_thresh) / step))
    thresholds = np.round(min_thresh + np.arange(n_steps + 1, dtype=float) * step, 6)
    thresholds = thresholds[thresholds <= max_thresh + 1e-9]
    if thresholds.size == 0:
        thresholds = np.array([round(min_thresh, 6)], dtype=float)

    # Shape (1, N) compared against (T, 1) -> boolean masks of shape (T, N).
    d1 = np.array([r["dist_lig1"] for r in results], dtype=float)[np.newaxis, :]
    d2 = np.array([r["dist_lig2"] for r in results], dtype=float)[np.newaxis, :]
    t_col = thresholds[:, np.newaxis]

    lig1_mask = (d1 < t_col) & (d2 >= t_col)
    lig2_mask = (d2 < t_col) & (d1 >= t_col)
    discrimination = lig1_mask.sum(axis=1) + lig2_mask.sum(axis=1)

    max_disc = int(np.max(discrimination))
    max_indices = np.flatnonzero(discrimination == max_disc)

    # Select midpoint of the longest contiguous maximal-discrimination plateau.
    breaks = np.where(np.diff(max_indices) > 1)[0] + 1
    runs = np.split(max_indices, breaks)
    best_run = max(runs, key=len)
    best_idx = int(best_run[len(best_run) // 2])
    best_thresh = float(thresholds[best_idx])

    lig1_results = [r for r, flag in zip(results, lig1_mask[best_idx]) if bool(flag)]
    lig2_results = [r for r, flag in zip(results, lig2_mask[best_idx]) if bool(flag)]
    both_mask = (d1[0] < best_thresh) & (d2[0] < best_thresh)
    neither_mask = (d1[0] >= best_thresh) & (d2[0] >= best_thresh)
    both_results = [r for r, flag in zip(results, both_mask) if bool(flag)]
    neither_results = [r for r, flag in zip(results, neither_mask) if bool(flag)]

    best_stats = {
        "lig1_wins": len(lig1_results),
        "lig1_files": [r["pdb_file"] for r in lig1_results],
        "lig1_results": lig1_results,
        "lig2_wins": len(lig2_results),
        "lig2_files": [r["pdb_file"] for r in lig2_results],
        "lig2_results": lig2_results,
        "both_bound": len(both_results),
        "both_files": [r["pdb_file"] for r in both_results],
        "both_results": both_results,
        "neither_bound": len(neither_results),
        "neither_files": [r["pdb_file"] for r in neither_results],
        "neither_results": neither_results,
    }

    return {
        "optimal_threshold": round(best_thresh, 2),
        "max_discrimination": max_disc,
        "stats": best_stats,
    }


def check_early_stop(
    results: list[dict[str, Any]],
    total_models_expected: int,
    fixed_threshold: float = 4.5,
) -> tuple[bool, int, int]:
    """
    Check whether either ligand holds an insurmountable majority at a fixed cutoff.

    Evaluating early stopping against a fixed conservative threshold avoids
    reclassifying earlier models as a dynamic threshold shifts.

    Args:
        results: Valid model analysis dicts parsed so far.
        total_models_expected: Total models expected for the match (`num_seeds * num_models`).
        fixed_threshold: Conservative interface distance cutoff in Angstroms.

    Returns:
        Tuple `(should_stop, lig1_wins, lig2_wins)`.
    """
    lig1_wins = sum(
        1
        for r in results
        if r["dist_lig1"] < fixed_threshold and r["dist_lig2"] >= fixed_threshold
    )
    lig2_wins = sum(
        1
        for r in results
        if r["dist_lig2"] < fixed_threshold and r["dist_lig1"] >= fixed_threshold
    )
    majority_wins = (total_models_expected // 2) + 1
    should_stop = max(lig1_wins, lig2_wins) >= majority_wins
    return should_stop, lig1_wins, lig2_wins
