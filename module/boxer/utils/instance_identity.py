"""Resolve multiple semantic hypotheses for the same observed 3D object."""

import numpy as np
from scipy.sparse import csr_matrix

from utils.instance_segmentation import canonical_label

SEATS = {
    "chair",
    "armchair",
    "sofa",
    "sofa_bed",
    "futon",
    "beanbag",
    "cushion",
    "bench",
}
PARTS = {"sink", "water_faucet", "kettle", "magazine", "cushion", "pillow"}

# These are alternative descriptions of one physical object, not a scene-wide
# renaming table. Geometry still has to establish the identity of every pair.
IDENTITY_FAMILIES = (
    {
        "chair",
        "folding_chair",
        "armchair",
        "chaise_longue",
        "sofa",
        "sofa_bed",
        "futon",
        "beanbag",
        "bench",
    },
    {"stool", "ottoman", "pouf"},
    {"table", "coffee_table", "end_table", "side_table", "dining_table"},
    {"lamp", "table_lamp", "floor_lamp", "lampshade", "oil_lamp"},
    {"bookshelf", "shelf", "shelving"},
    {"cabinet", "dresser", "chest_of_drawers", "file_cabinet", "sideboard"},
    {"blanket", "quilt", "comforter", "bedspread"},
    {"book", "hardback_book", "paperback_book"},
    {"vase", "pottery", "urn", "pitcher"},
    {"plant", "flower_arrangement", "bouquet"},
    {"rug", "runner", "carpet"},
)


def _family(label):
    label = canonical_label(label)
    return next(
        (i for i, names in enumerate(IDENTITY_FAMILIES) if label in names), label
    )


def _protected_labels(a, b):
    a, b = canonical_label(a), canonical_label(b)
    seats = SEATS | {"folding_chair", "chaise_longue", "stool", "ottoman"}
    tables = IDENTITY_FAMILIES[2]
    loose_contents = PARTS | {
        "book",
        "hardback_book",
        "paperback_book",
        "vase",
        "flowerpot",
        "plant",
        "flower_arrangement",
        "box",
        "hatbox",
        "gargoyle",
        "sculpture",
        "statue",
    }
    shelves = IDENTITY_FAMILIES[4]
    return bool(
        (a in seats and b in tables)
        or (b in seats and a in tables)
        or (a in {"cabinet", "dresser"} | tables and b in PARTS)
        or (b in {"cabinet", "dresser"} | tables and a in PARTS)
        or (a in seats | {"bed"} and b in {"cushion", "pillow", "blanket", "quilt"})
        or (b in seats | {"bed"} and a in {"cushion", "pillow", "blanket", "quilt"})
        or (
            a in {"plant", "flower_arrangement"}
            and b in {"vase", "flowerpot", "pottery"}
        )
        or (
            b in {"plant", "flower_arrangement"}
            and a in {"vase", "flowerpot", "pottery"}
        )
        or (a in shelves and b in loose_contents)
        or (b in shelves and a in loose_contents)
    )


def upright_box_overlap(a, b):
    """Exact volume/footprint overlap for the upright Boxer anchors."""
    import cv2

    def geometry(box):
        center = np.asarray(box["centroid"], float)
        size = np.asarray(box["axesLengths"], float)
        axes = np.asarray(box.get("normalizedAxes", np.eye(3)), float).reshape(3, 3)
        if not np.allclose(axes[2], [0, 0, 1], atol=1e-5):
            raise ValueError(
                "Physical identity matching requires upright Z-up Boxer anchors"
            )
        signs = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        polygon = ((signs * size[:2] / 2) @ axes[:2, :2] + center[:2]).astype(
            np.float32
        )
        return center, size, polygon

    ca, sa, pa = geometry(a)
    cb, sb, pb = geometry(b)
    xy, _ = cv2.intersectConvexConvex(pa, pb)
    xy = max(0.0, min(float(xy), float(np.prod(sa[:2])), float(np.prod(sb[:2]))))
    z = max(
        0.0,
        min(ca[2] + sa[2] / 2, cb[2] + sb[2] / 2)
        - max(ca[2] - sa[2] / 2, cb[2] - sb[2] / 2),
    )
    volume = xy * z
    va, vb = float(np.prod(sa)), float(np.prod(sb))
    aa, ab = float(np.prod(sa[:2])), float(np.prod(sb[:2]))
    return dict(
        iou=volume / max(va + vb - volume, 1e-12),
        containment=volume / max(min(va, vb), 1e-12),
        xy_containment=xy / max(min(aa, ab), 1e-12),
        xy_area_ratio=min(aa, ab) / max(aa, ab, 1e-12),
        xy_distance=float(np.linalg.norm(ca[:2] - cb[:2])),
    )


def boxer_identity_pair(a, b, anchor_a, anchor_b, intersection, size_a, size_b):
    """Use original Boxer geometry before SAM's competing masks partition it.

    A label-specific mask can contain only a chair seat or a lamp base, so its
    overlap with the winning mask is not a reliable identity gate. Strong
    coincident Boxer anchors establish identity even for disjoint mask surfaces.
    Weaker/partial anchors still require mask agreement and geometric containment.
    """
    old = identity_pair(a, b, intersection, size_a, size_b)
    original = upright_box_overlap(anchor_a, anchor_b)
    observed = upright_box_overlap(a["obb"], b["obb"])
    same_family = _family(a["label"]) == _family(b["label"])
    protected = _protected_labels(a["label"], b["label"])
    if (
        {canonical_label(a["label"]), canonical_label(b["label"])}
        == {"beanbag", "cushion"}
        and original["iou"] >= 0.65
        and old["mask_containment"] >= 0.75
        and intersection >= 100
    ):
        # A whole beanbag is also called a cushion by the detector. A small
        # removable cushion has a different anchor and remains protected.
        protected = False
    ca, cb = np.asarray(anchor_a["centroid"]), np.asarray(anchor_b["centroid"])
    sa, sb = np.asarray(anchor_a["axesLengths"]), np.asarray(anchor_b["axesLengths"])
    close = (
        np.linalg.norm(ca - cb)
        <= 0.30 * min(np.linalg.norm(sa), np.linalg.norm(sb)) + 0.08
    )
    reasons = []
    if close and original["iou"] >= 0.65:
        reasons.append("coincident_original_Boxer_anchors")
    if same_family and close and original["iou"] >= 0.30:
        reasons.append("same_physical_family_and_original_Boxer_overlap")
    if close and original["iou"] >= 0.50 and observed["containment"] >= 0.60:
        reasons.append("same_Boxer_volume_with_nested_observed_surfaces")
    if (
        same_family
        and original["iou"] >= 0.10
        and observed["containment"] >= 0.60
        and old["mask_containment"] >= 0.50
        and intersection >= 100
    ):
        reasons.append("partial_anchor_with_shared_multiview_mask_support")
    # A tabletop or shelf board must not become another table/bookcase. This
    # rule is restricted to rigid object families; cushions and books on top of
    # furniture remain independent objects.
    rigid = _family(a["label"]) in {0, 1, 2, 3, 4, "mirror", "window"}
    xy_limit = 0.25 * min(np.linalg.norm(sa[:2]), np.linalg.norm(sb[:2])) + 0.05
    if (
        same_family
        and rigid
        and (original["containment"] >= 0.85 or observed["containment"] >= 0.85)
        and original["xy_containment"] >= 0.85
        and original["xy_area_ratio"] >= 0.45
        and original["xy_distance"] <= xy_limit
    ):
        reasons.append("contained_surface_fragment_of_same_Boxer_object")
    if (
        same_family
        and rigid
        and close
        and original["iou"] >= 0.05
        and observed["containment"] >= 0.95
        and original["xy_distance"] <= 0.15
    ):
        reasons.append("nested_surface_fragment_with_coincident_Boxer_center")
    if (
        same_family
        and rigid
        and min(sa[2], sb[2]) <= 0.35 * max(sa[2], sb[2])
        and observed["containment"] >= 0.80
        and observed["xy_containment"] >= 0.85
        and original["xy_containment"] >= 0.70
        and original["xy_area_ratio"] >= 0.40
        and original["xy_distance"] <= xy_limit
    ):
        reasons.append("thin_surface_fragment_with_Boxer_footprint_agreement")
    if (
        not protected
        and original["containment"] >= 0.60
        and original["xy_containment"] >= 0.75
        and original["xy_area_ratio"] >= 0.35
        and original["xy_distance"] <= 0.10
        and observed["containment"] >= 0.90
        and old["mask_containment"] >= 0.35
        and intersection >= 100
    ):
        reasons.append("nested_semantic_hypothesis_with_shared_mask_evidence")
    if (
        same_family
        and close
        and observed["containment"] >= 0.90
        and original["xy_distance"] <= 0.15
        and old["mask_containment"] >= 0.35
        and intersection >= 100
    ):
        reasons.append("coincident_observed_surface_with_mask_agreement")
    if old["accepted"]:
        reasons.append("stable_multiview_identity")
    return {
        **old,
        "accepted": bool(reasons) and not protected,
        "protected_distinct_objects": protected,
        "same_physical_family": same_family,
        "original_box_overlap": original,
        "observed_box_overlap": observed,
        "identity_reasons": reasons,
    }


def resolve_boxer_identities(
    objects, anchors, support, views, evidence, preferred_labels=()
):
    """Assign one ID per direct original-Boxer identity, without overlap chains."""
    support = csr_matrix(support, dtype=np.int32)
    intersections = (support @ support.T).toarray()
    sizes = np.asarray(support.sum(axis=1)).ravel()
    priority = {
        name: len(preferred_labels) - i for i, name in enumerate(preferred_labels)
    }
    order = sorted(
        range(len(objects)),
        key=lambda i: (
            priority.get(objects[i]["label"], 0) if views[i] >= 5 else 0,
            int(views[i]),
            float(evidence[i]),
        ),
        reverse=True,
    )
    groups, decisions = [], []
    for i in order:
        matches = []
        for group in groups:
            j = group[0]
            metrics = boxer_identity_pair(
                objects[j],
                objects[i],
                anchors[j],
                anchors[i],
                intersections[j, i],
                sizes[j],
                sizes[i],
            )
            # An already validated whole-object alias may see a fragment the
            # representative's mask missed (e.g. globe on a lamp base). Require
            # direct geometric containment in the representative, and a member
            # whose full Boxer anchor itself coincides with the representative.
            # This cannot link spatially separate objects through mask chains.
            overlap = metrics["original_box_overlap"]
            if (
                not metrics["accepted"]
                and not metrics["protected_distinct_objects"]
                and overlap["containment"] >= 0.80
                and overlap["xy_containment"] >= 0.80
                and overlap["xy_distance"] <= 0.10
            ):
                for member in group[1:]:
                    same_anchor = (
                        upright_box_overlap(anchors[j], anchors[member])["iou"] >= 0.65
                    )
                    shared = intersections[member, i] / max(
                        1, min(sizes[member], sizes[i])
                    )
                    if (
                        same_anchor
                        and shared >= 0.80
                        and intersections[member, i] >= 100
                    ):
                        metrics["accepted"] = True
                        metrics["identity_reasons"].append(
                            "contained_fragment_confirmed_by_same_anchor_alias"
                        )
                        metrics["confirming_member_id"] = objects[member]["id"]
                        break
            if metrics["accepted"] and min(views[i], views[j]) >= 3:
                matches.append((group, metrics))
        if len(matches) == 1:
            group, metrics = matches[0]
            decisions.append(
                dict(
                    representative_id=objects[group[0]]["id"],
                    member_id=objects[i]["id"],
                    **metrics,
                )
            )
            group.append(i)
        else:
            groups.append([i])
    groups.sort(key=lambda group: min(objects[i]["id"] for i in group))
    return groups, decisions


def identity_pair(a, b, intersection, size_a, size_b):
    """Require stable common mask support and comparable, co-located geometry.

    Containment alone is insufficient: a cushion, sink or tabletop may be part
    of another object's mask. The observed two largest dimensions must also be
    comparable. Seat/table and cabinet/sink conflicts remain separate identities.
    """
    la, lb = canonical_label(a["label"]), canonical_label(b["label"])
    iom = float(intersection / max(1, min(size_a, size_b)))
    iou = float(intersection / max(1, size_a + size_b - intersection))
    sa = np.sort(np.asarray(a["obb"]["axesLengths"], float))
    sb = np.sort(np.asarray(b["obb"]["axesLengths"], float))
    area_ratio = float(
        min(np.prod(sa[-2:]), np.prod(sb[-2:]))
        / max(np.prod(sa[-2:]), np.prod(sb[-2:]), 1e-12)
    )
    distance = float(
        np.linalg.norm(np.asarray(a["obb"]["centroid"]) - b["obb"]["centroid"])
    )
    center_limit = float(0.25 * min(np.linalg.norm(sa), np.linalg.norm(sb)) + 0.10)
    protected = (
        (la in SEATS and lb == "table")
        or (lb in SEATS and la == "table")
        or (la in {"cabinet", "table"} and lb in PARTS)
        or (lb in {"cabinet", "table"} and la in PARTS)
        or (la in {"sofa", "sofa_bed"} and lb in {"cushion", "pillow"})
        or (lb in {"sofa", "sofa_bed"} and la in {"cushion", "pillow"})
    )
    accepted = (
        not protected
        and intersection >= 100
        and iom >= 0.75
        and area_ratio >= 0.35
        and distance <= center_limit
    )
    return {
        "accepted": bool(accepted),
        "mask_containment": iom,
        "mask_iou": iou,
        "observed_area_ratio": area_ratio,
        "center_distance_m": distance,
        "center_limit_m": center_limit,
        "protected_distinct_objects": protected,
    }


def resolve_identities(objects, support, views, evidence, preferred_labels=()):
    """Group by direct agreement with a representative, avoiding transitive chains.

    Preferences only choose among labels already supported on that object in at
    least five views. Distinct objects with the same name never merge by name.
    """
    support = csr_matrix(support, dtype=np.int32)
    intersection = (support @ support.T).toarray()
    sizes = np.asarray(support.sum(axis=1)).ravel()
    priorities = {
        name: len(preferred_labels) - i for i, name in enumerate(preferred_labels)
    }

    def rank(i):
        priority = priorities.get(objects[i]["label"], 0) if views[i] >= 5 else 0
        return priority, int(views[i]), float(evidence[i])

    order = sorted(range(len(objects)), key=rank, reverse=True)
    groups, pairs = [], []
    for index in order:
        matches = []
        for group in groups:
            representative = group[0]
            metrics = identity_pair(
                objects[representative],
                objects[index],
                intersection[representative, index],
                sizes[representative],
                sizes[index],
            )
            if min(views[representative], views[index]) < 3:
                metrics["accepted"] = False
            if metrics["accepted"]:
                matches.append((metrics["mask_containment"], group, metrics))
        # A hypothesis overlapping two established objects is ambiguous. Do not
        # bridge those identities through a large, inaccurate mask.
        if len(matches) == 1:
            _, group, metrics = matches[0]
            pairs.append(
                {
                    "representative_id": objects[group[0]]["id"],
                    "member_id": objects[index]["id"],
                    **metrics,
                }
            )
            group.append(index)
        else:
            groups.append([index])
    groups.sort(key=lambda group: min(objects[i]["id"] for i in group))
    return groups, pairs
