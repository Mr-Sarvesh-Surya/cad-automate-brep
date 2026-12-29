import numpy as np
import pytest
from pydantic import ValidationError

from cad_automate.schemas import (
    CandidateGroup,
    ContactResult,
    FaceDescriptor,
    GroupSignature,
    MateMatch,
    PairwiseRelation,
    PartInstance,
    RunReport,
    Tolerances,
)


def face(part="p0", fid=0, **kw):
    base = dict(
        part_id=part, part_name="part", face_id=fid, surface_type="plane",
        direction=(0, 0, 1), origin=(0, 0, 0), area=1.0,
        bbox_min=(0, 0, 0), bbox_max=(1, 1, 0),
    )
    base.update(kw)
    return FaceDescriptor(**base)


def match(iid, contacts):
    return MateMatch(
        instance_id=iid,
        part_ids=sorted({c.target_part_id for c in contacts}),
        contacts=contacts,
        fit_type="exact_fit", free_dofs="rigid",
        max_gap_mm=0.0, min_gap_mm=0.0, residual_error=0.0,
        transform_4x4=np.eye(4).tolist(),
    )


def test_tolerances_defaults_and_order():
    t = Tolerances()
    assert t.exact_gap_mm <= t.clearance_max_mm
    with pytest.raises(ValidationError):
        Tolerances(exact_gap_mm=1.0, clearance_max_mm=0.5)


def test_face_requires_surface_params():
    with pytest.raises(ValidationError):
        face(surface_type="cylinder")  # no radius
    with pytest.raises(ValidationError):
        face(surface_type="cone")  # no half angle
    assert face(surface_type="cylinder", radius=5.0).key == ("p0", 0)


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        face(bogus=1)


def test_relation_canonical_order():
    with pytest.raises(ValidationError):
        PairwiseRelation(idx_a=1, idx_b=0, kind="plane_plane", angle_deg=0)
    r = PairwiseRelation(idx_a=0, idx_b=1, kind="plane_plane", angle_deg=180, distance_mm=None)
    assert r.distance_mm is None


def test_signature_bounds():
    with pytest.raises(ValidationError):
        GroupSignature(query_part_id="q", query_faces=[face()], anchor_idx=1)
    rel = PairwiseRelation(idx_a=0, idx_b=3, kind="plane_plane", angle_deg=0)
    with pytest.raises(ValidationError):
        GroupSignature(query_part_id="q", query_faces=[face(), face(fid=1)], relations=[rel])


def test_candidate_group_spans_parts():
    g = CandidateGroup(face_mapping={0: ("shaft", 4), 1: ("hub", 2), 2: ("hub", 3)})
    assert g.part_ids == ["hub", "shaft"]
    assert g.physical_key == frozenset({("shaft", 4), ("hub", 2), ("hub", 3)})


def test_match_validation_and_key():
    c1 = ContactResult(query_face_id=0, target_part_id="shaft", target_face_id=4, signed_gap_mm=0.0)
    c2 = ContactResult(query_face_id=1, target_part_id="hub", target_face_id=2, signed_gap_mm=0.0)
    m = match(0, [c1, c2])
    assert m.physical_key == frozenset({("shaft", 4), ("hub", 2)})
    with pytest.raises(ValidationError):
        MateMatch(**{**m.model_dump(), "transform_4x4": [[1.0]]})
    with pytest.raises(ValidationError):
        MateMatch(**{**m.model_dump(), "min_gap_mm": 1.0, "max_gap_mm": 0.0})


def test_report_by_part_and_json_roundtrip():
    c = lambda p, f: ContactResult(query_face_id=0, target_part_id=p, target_face_id=f, signed_gap_mm=0.0)
    rep = RunReport(
        query_step="k.step", query_face_ids=[1, 2], target_step="a.step",
        tolerances=Tolerances(),
        matches=[match(0, [c("shaft", 1), c("hub", 2)]), match(1, [c("plate", 5)])],
    )
    assert rep.by_part == {"hub": [0], "plate": [1], "shaft": [0]}
    again = RunReport.model_validate_json(rep.model_dump_json())
    assert again == rep


def test_part_instance_location_shape():
    p = PartInstance("0:1", "x", "proto", np.eye(4), shape=object())
    assert p.location_4x4.shape == (4, 4)
    with pytest.raises(ValueError):
        PartInstance("0:1", "x", "proto", np.eye(3), shape=object())
