from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from kalpa.models import CaseResult, EvalRun, MerkleProofStep, RunAttestation


def _canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def hash_case_leaf(case_result: CaseResult) -> str:
    """Compute domain-separated (0x00) SHA-256 leaf hash of a CaseResult."""
    payload = case_result.model_dump(mode="json")
    return hashlib.sha256(b"\x00" + _canonical_json_bytes(payload)).hexdigest()


def hash_internal_node(left_hex: str, right_hex: str) -> str:
    """Compute domain-separated (0x01) SHA-256 hash of two child Merkle nodes."""
    left_bytes = bytes.fromhex(left_hex)
    right_bytes = bytes.fromhex(right_hex)
    return hashlib.sha256(b"\x01" + left_bytes + right_bytes).hexdigest()


@dataclass
class MerkleTree:
    """Deterministic binary SHA-256 Merkle tree over case results."""

    root: str
    ordered_case_ids: list[str]
    leaf_hashes: dict[str, str]
    levels: list[list[str]]

    def get_inclusion_proof(self, case_id: str) -> list[MerkleProofStep]:
        """Generate a Merkle inclusion proof for a given case_id."""
        if case_id not in self.ordered_case_ids:
            raise KeyError(f"Case '{case_id}' not present in Merkle tree.")

        idx = self.ordered_case_ids.index(case_id)
        proof: list[MerkleProofStep] = []
        for level in self.levels[:-1]:
            is_right = idx % 2 == 1
            sibling_idx = idx - 1 if is_right else idx + 1
            if sibling_idx >= len(level):
                sibling_idx = idx
            proof.append(
                MerkleProofStep(
                    sibling_hash=level[sibling_idx],
                    position="left" if is_right else "right",
                )
            )
            idx //= 2
        return proof


def build_merkle_tree_from_leaves(ordered_pairs: list[tuple[str, str]]) -> MerkleTree:
    """Construct a deterministic binary Merkle tree from precomputed (case_id, leaf_hash) pairs."""
    if not ordered_pairs:
        empty_root = hashlib.sha256(b"kalpa:merkle:empty").hexdigest()
        return MerkleTree(
            root=empty_root,
            ordered_case_ids=[],
            leaf_hashes={},
            levels=[[empty_root]],
        )

    sorted_pairs = sorted(ordered_pairs, key=lambda pair: pair[0])
    ordered_ids = [cid for cid, _ in sorted_pairs]
    leaf_map = {cid: lh for cid, lh in sorted_pairs}
    current_level = [lh for _, lh in sorted_pairs]
    levels: list[list[str]] = [list(current_level)]

    while len(current_level) > 1:
        next_level: list[str] = []
        for i in range(0, len(current_level), 2):
            left = current_level[i]
            right = current_level[i + 1] if i + 1 < len(current_level) else left
            next_level.append(hash_internal_node(left, right))
        levels.append(next_level)
        current_level = next_level

    return MerkleTree(
        root=current_level[0],
        ordered_case_ids=ordered_ids,
        leaf_hashes=leaf_map,
        levels=levels,
    )


def build_merkle_tree(results: list[CaseResult]) -> MerkleTree:
    """Build a deterministic SHA-256 Merkle tree from CaseResult items sorted by case_id."""
    pairs = [(r.case_id, hash_case_leaf(r)) for r in results]
    return build_merkle_tree_from_leaves(pairs)


def compute_merkle_root(results: list[CaseResult]) -> str:
    """Compute the deterministic Merkle root hex digest for a list of CaseResults."""
    return build_merkle_tree(results).root


def verify_inclusion_proof(
    leaf_hash: str,
    proof: list[MerkleProofStep],
    merkle_root: str,
) -> bool:
    """Verify a single leaf's Merkle inclusion proof against the expected root."""
    current = leaf_hash
    for step in proof:
        if step.position == "left":
            current = hash_internal_node(step.sibling_hash, current)
        else:
            current = hash_internal_node(current, step.sibling_hash)
    return current == merkle_root


def _compute_manifest_sha256(attestation: RunAttestation) -> str:
    manifest: dict[str, object] = {
        "schema_version": attestation.schema_version,
        "run_id": attestation.run_id,
        "merkle_root": attestation.merkle_root,
        "leaf_hashes": attestation.leaf_hashes,
        "leaf_count": attestation.leaf_count,
        "git_commit": attestation.git_commit,
        "git_branch": attestation.git_branch,
        "model": attestation.model,
        "suite_path": attestation.suite_path,
        "pass_rate": round(attestation.pass_rate, 6),
        "avg_score": round(attestation.avg_score, 6),
        "economy": attestation.economy.model_dump(mode="json"),
        "created_at": attestation.created_at,
    }
    if attestation.stats is not None:
        manifest["stats"] = attestation.stats.model_dump(mode="json")
    if attestation.calibration is not None:
        manifest["calibration"] = attestation.calibration.model_dump(mode="json")
    return hashlib.sha256(_canonical_json_bytes(manifest)).hexdigest()


def create_attestation(run: EvalRun) -> RunAttestation:
    """Generate a verifiable RunAttestation containing leaf hashes and all inclusion proofs."""
    tree = build_merkle_tree(run.results)
    proofs = {
        cid: tree.get_inclusion_proof(cid)
        for cid in tree.ordered_case_ids
    }
    attestation = RunAttestation(
        run_id=run.run_id,
        merkle_root=tree.root,
        leaf_hashes=tree.leaf_hashes,
        leaf_count=len(tree.ordered_case_ids),
        proofs_by_case=proofs,
        git_commit=run.git_commit,
        git_branch=run.git_branch,
        model=run.model,
        suite_path=run.suite_path,
        pass_rate=round(run.pass_rate, 6),
        avg_score=round(run.avg_score, 6),
        economy=run.economy,
        stats=run.stats,
        calibration=run.calibration,
    )
    attestation.manifest_sha256 = _compute_manifest_sha256(attestation)
    return attestation


def verify_attestation(
    attestation: RunAttestation,
    run: EvalRun | None = None,
) -> tuple[bool, list[str]]:
    """Verify cryptographic integrity of a RunAttestation and optionally against an EvalRun."""
    errors: list[str] = []

    expected_manifest = _compute_manifest_sha256(attestation)
    if attestation.manifest_sha256 != expected_manifest:
        errors.append("Manifest SHA-256 mismatch: attestation metadata was modified.")

    if attestation.leaf_count != len(attestation.leaf_hashes):
        errors.append(
            f"Leaf count mismatch: declared {attestation.leaf_count}, found {len(attestation.leaf_hashes)}."
        )

    rebuilt_tree = build_merkle_tree_from_leaves(list(attestation.leaf_hashes.items()))
    if rebuilt_tree.root != attestation.merkle_root:
        errors.append(
            f"Recomputed Merkle root {rebuilt_tree.root[:12]} != attested {attestation.merkle_root[:12]}."
        )

    for case_id, leaf_hash in attestation.leaf_hashes.items():
        proof = attestation.proofs_by_case.get(case_id)
        if proof is None:
            errors.append(f"Missing inclusion proof for case '{case_id}'.")
            continue
        if not verify_inclusion_proof(leaf_hash, proof, attestation.merkle_root):
            errors.append(f"Invalid Merkle inclusion proof for case '{case_id}'.")

    if run is not None:
        if run.run_id != attestation.run_id:
            errors.append(f"Run ID mismatch: run={run.run_id}, attestation={attestation.run_id}.")
        run_root = compute_merkle_root(run.results)
        if run_root != attestation.merkle_root:
            errors.append(
                f"Run results Merkle root {run_root[:12]} != attested {attestation.merkle_root[:12]}."
            )
        run_cases = {r.case_id: r for r in run.results}
        if set(run_cases.keys()) != set(attestation.leaf_hashes.keys()):
            errors.append("Set of case IDs in run differs from attested leaf_hashes.")
        else:
            for case_id, case_res in run_cases.items():
                actual_leaf = hash_case_leaf(case_res)
                if actual_leaf != attestation.leaf_hashes[case_id]:
                    errors.append(f"Case '{case_id}' content hash does not match attested leaf.")

    return len(errors) == 0, errors
