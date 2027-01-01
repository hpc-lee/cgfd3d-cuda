"""Interface contract between the 3D Python runner and the C++ extension."""

from __future__ import annotations

from typing import Any, Dict, Iterable

def solver_ncmp(md) -> int:
    kind = int(getattr(md, "kind", 0))
    if kind == 1:
        return 4
    if kind == 5 and int(getattr(md, "visco_kind", 0)) == 2:
        return 9 + 6 * int(getattr(md, "nmaxwell", 0))
    return 9


METADATA_KEYS = frozenset({
    "steps", "ncmp", "medium_type", "visco_type", "is_acoustic",
    "cmp_names", "receivers", "lines", "snapshots",
})
RECEIVER_META_KEYS = frozenset({
    "name", "x", "y", "z", "di", "dj", "dk", "i", "j", "k",
    "owned", "lam0", "mu0",
})
LINE_META_KEYS = frozenset({
    "name", "seq", "nr", "recv_seq", "recv_x", "recv_y", "recv_z",
    "local_slots",
})
SNAPSHOT_META_KEYS = frozenset({
    "name", "i1", "j1", "k1", "ni", "nj", "nk",
    "di", "dj", "dk", "it1", "dit",
    "i1_to_glob", "j1_to_glob", "k1_to_glob",
    "out_vel", "out_stress", "out_strain", "is_acoustic",
})
HALO_PLAN_KEYS = frozenset({
    "active", "ncmp", "neighbors", "nx", "ny", "nz",
    "xcount", "ycount", "zcount",
})
SNAPSHOT_META_FIELD_KEYS = frozenset({
    "index", "name", "times", "local_active", "local_i0", "local_j0",
    "local_k0", "local_ni", "local_nj", "local_nk",
})


def snapshot_fields(info: Dict[str, Any]) -> tuple:
    """Return the snapshot data keys implied by a metadata snapshot entry."""
    fields = []
    if int(info.get("out_vel", 0)) == 1:
        fields.extend(("Vx", "Vy", "Vz"))
    if int(info.get("out_stress", 0)) == 1:
        if int(info.get("is_acoustic", 0)) == 1:
            fields.append("Tii")
        else:
            fields.extend(("Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz"))
    if int(info.get("out_strain", 0)) == 1 and (
            int(info.get("is_acoustic", 0)) == 0):
        fields.extend(("Exx", "Eyy", "Ezz", "Exy", "Exz", "Eyz"))
    return tuple(fields)


def _check_keys(obj: Any, expected: Iterable[str], where: str) -> None:
    if not isinstance(obj, dict):
        raise RuntimeError(f"{where}: expected a dict, got {type(obj)}")
    got = set(obj)
    expected = set(expected)
    if got != expected:
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        raise RuntimeError(
            f"{where}: interface keys mismatch; missing={missing}, "
            f"extra={extra}"
        )


def validate_metadata(meta: Any) -> None:
    _check_keys(meta, METADATA_KEYS, "metadata")
    for i, rec in enumerate(meta["receivers"]):
        _check_keys(rec, RECEIVER_META_KEYS, f"metadata.receivers[{i}]")
    for i, line in enumerate(meta["lines"]):
        _check_keys(line, LINE_META_KEYS, f"metadata.lines[{i}]")
    for i, snap in enumerate(meta["snapshots"]):
        _check_keys(snap, SNAPSHOT_META_KEYS, f"metadata.snapshots[{i}]")


def validate_halo_plan(plan: Any) -> None:
    _check_keys(plan, HALO_PLAN_KEYS, "halo_plan")
    if len(plan["neighbors"]) != 6:
        raise RuntimeError("halo_plan.neighbors must have 6 entries")
