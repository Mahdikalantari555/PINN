#!/usr/bin/env python3
"""Record the owner's explicit authorization of one split proposal as a locked manifest.

This is the only supported way a proposal becomes usable for real training. It
never edits the proposal: it writes a new file that carries the owner's written
statement, who gave it, when, and the SHA-256 of the proposal that was approved.
A real-data run refuses a manifest whose flags are set without such a statement.

The agent operating this repository must not run this command on its own
initiative: the statement has to come from the owner.

Usage:
  python -X utf8 scratch/radiant_aux/lock_split_proposal.py \\
    --proposal scratch/results/radiant_split_proposal_v3.json \\
    --out scratch/results/radiant_split_locked.json \\
    --authorization-statement "<the owner's own words>" --authorized-by owner
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

AUX = Path(__file__).resolve().parent
sys.path.insert(0, str(AUX.parent / "experimental_wcfm"))
from radiant.real_data import PROPOSAL_SCHEMA, locked_split_from_proposal  # noqa: E402


def lock_proposal(proposal: dict, proposal_sha256: str, statement: str, authorized_by: str,
                  locked_utc: str) -> dict:
    """A copy of an admissible proposal marked locked, with the authorization on record."""
    if not statement.strip() or not authorized_by.strip():
        raise ValueError("a non-empty authorization statement and the authorizing party are required")
    if proposal.get("schema_version") != PROPOSAL_SCHEMA:
        raise ValueError(f"not a {PROPOSAL_SCHEMA} proposal")
    check = proposal.get("embargo_check") or {}
    if check.get("compliant") is not True or proposal.get("embargo_violations"):
        raise ValueError("a proposal that violates its own embargo cannot be locked")
    if proposal.get("buffer_farms"):
        raise ValueError("a variant that drops farms as buffers needs an explicit owner decision recorded first")
    locked = dict(proposal)
    locked.update({
        "status": "LOCKED", "owner_authorized": True, "locked": True,
        "authorization_statement": statement.strip(), "authorized_by": authorized_by.strip(),
        "locked_utc": locked_utc, "source_proposal_sha256": proposal_sha256,
        "claim_boundary": ("Owner-locked split. It authorizes training and a single evaluation of the "
                           "test partition under this exact farm/year assignment; it is not a result."),
    })
    locked_split_from_proposal(locked)  # the manifest must be usable, or nothing is written
    return locked


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--proposal", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="new file; an existing file is never overwritten")
    p.add_argument("--authorization-statement", required=True, help="the owner's own words")
    p.add_argument("--authorization-statement-file", type=Path, help="read the statement from a file instead")
    p.add_argument("--authorized-by", required=True)
    args = p.parse_args(argv)
    statement = (args.authorization_statement_file.read_text(encoding="utf-8") if args.authorization_statement_file
                 else args.authorization_statement)
    raw = args.proposal.read_bytes()
    try:
        locked = lock_proposal(json.loads(raw), hashlib.sha256(raw).hexdigest(), statement, args.authorized_by,
                               datetime.now(timezone.utc).isoformat())
    except (ValueError, PermissionError, RuntimeError, KeyError) as exc:
        print(f"[lock-split] refused: {exc}")
        return 2
    if args.out.exists():
        print(f"[lock-split] refused: {args.out} already exists; a locked manifest is never overwritten")
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(locked, indent=2) + "\n")
    print(f"[lock-split] locked manifest written -> {args.out} (embargo {locked['embargo_m']} m, "
          f"source proposal {locked['source_proposal_sha256'][:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
