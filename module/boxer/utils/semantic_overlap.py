"""Suppress redundant object semantics without deleting scene geometry."""

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial import cKDTree

from utils.instance_identity import upright_box_overlap
from utils.instance_segmentation import canonical_label

OVERLAP_VERSION = 1
ALIASES = (
    {
        "overhead_light",
        "recessed_light",
        "ceiling_light",
        "fluorescent_light",
        "light_fixture",
    },
    {"monitor", "computer_monitor", "tv", "television"},
    {
        "chair",
        "armchair",
        "folding_chair",
        "electric_chair",
        "office_chair",
        "swivel_chair",
    },
    {"radiator", "heater"},
)


@dataclass(frozen=True)
class OverlapConfig:
    iou: float = 0.50
    containment: float = 0.80
    box_padding_m: float = 0.03
    transfer_distance_m: float = 0.05
    compound_child_containment: float = 0.65
    compound_score_ratio: float = 2.0

    def __post_init__(self):
        if not all(math.isfinite(value) for value in asdict(self).values()):
            raise ValueError("Overlap settings must be finite")
        if not 0 < self.iou <= 1 or not 0 < self.containment <= 1:
            raise ValueError("Overlap thresholds must be in (0, 1]")
        if self.box_padding_m < 0 or self.transfer_distance_m <= 0:
            raise ValueError(
                "Geometry tolerances must be nonnegative, with positive transfer distance"
            )
        if (
            not 0 < self.compound_child_containment <= 1
            or self.compound_score_ratio < 1
        ):
            raise ValueError("Invalid compound suppression thresholds")


def family(label):
    name = canonical_label(label)
    return next(
        ("alias_" + str(i) for i, names in enumerate(ALIASES) if name in names), name
    )


def inside_box(points, box, padding):
    axes = np.asarray(box["normalizedAxes"], float).reshape(3, 3)
    local = (points - np.asarray(box["centroid"])) @ axes.T
    return (np.abs(local) <= np.asarray(box["axesLengths"]) / 2 + padding).all(axis=1)


def independent_views(obj):
    hypotheses = obj.get("semantic_hypotheses", [])
    return max(
        [
            float(obj.get("median_view_support", 0)),
            float(obj.get("support_views", 0)),
            *[float(h.get("support_views", 0)) for h in hypotheses],
            1.0,
        ]
    )


def suppress_overlaps(objects, points, instance_ids, config=None):
    """Return compact labels, survivor objects and an auditable suppression plan.

    Duplicate semantics need compatible labels and strong observed-box overlap.
    A compound hypothesis must span multiple separate, stronger smaller objects.
    Removed points transfer only to nearby survivor surfaces inside their boxes;
    unsupported points become unassigned. Input points and labels are not edited.
    """
    config = config or OverlapConfig()
    points, ids = np.asarray(points), np.asarray(instance_ids)
    if points.shape != (len(ids), 3) or not np.isfinite(points).all():
        raise ValueError("Expected finite Nx3 points and matching labels")
    by_id = {obj["id"]: obj for obj in objects}
    if (
        len(by_id) != len(objects)
        or any(i <= 0 for i in by_id)
        or set(np.unique(ids)) - {0} - set(by_id)
    ):
        raise ValueError("Invalid instance IDs")
    selected = {i: np.flatnonzero(ids == i) for i in by_id}
    if any(not len(index) for index in selected.values()):
        raise ValueError("An instance contains no working points")
    scores = {
        i: math.sqrt(len(selected[i])) * math.log1p(independent_views(by_id[i]))
        for i in by_id
    }
    order = sorted(by_id, key=lambda i: (-scores[i], i))
    kept, removed = [], {}
    for i in order:
        obj = by_id[i]
        matches = []
        for j in kept:
            other = by_id[j]
            if family(obj["label"]) != family(other["label"]):
                continue
            overlap = upright_box_overlap(obj["obb"], other["obb"])
            if (
                overlap["iou"] < config.iou
                or overlap["containment"] < config.containment
            ):
                continue
            coverage = float(
                inside_box(
                    points[selected[i]], other["obb"], config.box_padding_m
                ).mean()
            )
            # Thin fixtures can have noisy support near their rims. Other
            # categories require almost all of the weaker surface to coincide.
            minimum_coverage = 0.5 if family(obj["label"]) == "alias_0" else 0.8
            if coverage >= minimum_coverage:
                matches.append((j, overlap, coverage))
        if len(matches) == 1:
            j, overlap, coverage = matches[0]
            removed[i] = dict(
                reason="duplicate_semantics",
                targets=[j],
                box_overlap=overlap,
                point_coverage_by_target=coverage,
            )
        else:
            kept.append(i)

    # Smaller candidates are considered first so every selected child survives
    # its own compound check. No connected-component/overlap chain is merged.
    spans = {i: float(max(by_id[i]["obb"]["axesLengths"][:2])) for i in kept}
    for i in sorted(kept, key=lambda j: (spans[j], j)):
        if i in removed:
            continue
        obj, children = by_id[i], []
        if family(obj["label"]) not in {"alias_0", "alias_1", "alias_2", "alias_3"}:
            continue
        for j in sorted(kept, key=lambda k: (-scores[k], k)):
            if (
                j == i
                or j in removed
                or family(obj["label"]) != family(by_id[j]["label"])
            ):
                continue
            if spans[j] > spans[i] / 1.5 or scores[j] < scores[i] * 0.65:
                continue
            overlap = upright_box_overlap(obj["obb"], by_id[j]["obb"])
            center = np.asarray(by_id[j]["obb"]["centroid"])[None]
            if (
                overlap["containment"] < config.compound_child_containment
                or not inside_box(center, obj["obb"], config.box_padding_m)[0]
            ):
                continue
            if any(
                upright_box_overlap(by_id[j]["obb"], by_id[k]["obb"])["iou"] > 0.05
                for k in children
            ):
                continue
            children.append(j)
        if (
            len(children) >= 2
            and sum(scores[j] for j in children)
            >= config.compound_score_ratio * scores[i]
        ):
            coverage = np.logical_or.reduce(
                [
                    inside_box(
                        points[selected[i]], by_id[j]["obb"], config.box_padding_m
                    )
                    for j in children
                ]
            )
            removed[i] = dict(
                reason="compound_box_spans_separate_stronger_objects",
                targets=children,
                point_coverage_by_targets=float(coverage.mean()),
            )

    survivors = sorted(set(by_id) - set(removed))
    compact = {old: new for new, old in enumerate(survivors, 1)}
    new_ids = np.zeros(len(ids), np.uint32)
    for i in survivors:
        new_ids[selected[i]] = compact[i]
    trees = {i: cKDTree(points[selected[i]]) for i in survivors}
    decisions = []

    def surviving_targets(i):
        if i not in removed:
            return {i}
        return set().union(*(surviving_targets(j) for j in removed[i]["targets"]))

    for i, decision in sorted(removed.items()):
        candidates = sorted(surviving_targets(i))
        index = selected[i]
        closest = np.full(len(index), config.transfer_distance_m)
        owners = np.zeros(len(index), np.uint32)
        for j in candidates:
            within = inside_box(points[index], by_id[j]["obb"], config.box_padding_m)
            local = np.flatnonzero(within)
            if not len(local):
                continue
            distance, _ = trees[j].query(points[index[local]], workers=1)
            better = distance <= closest[local]
            chosen = local[better]
            closest[chosen] = distance[better]
            owners[chosen] = compact[j]
        new_ids[index] = owners
        decisions.append(
            dict(
                id=i,
                label=by_id[i]["label"],
                score=scores[i],
                independent_views=independent_views(by_id[i]),
                **decision,
                surviving_target_ids=candidates,
                surviving_target_labels=[by_id[j]["label"] for j in candidates],
                transferred_working_points=int(np.count_nonzero(owners)),
                unassigned_working_points=int(np.count_nonzero(owners == 0)),
            )
        )
    report = dict(
        version=OVERLAP_VERSION,
        config=asdict(config),
        instances_before=len(objects),
        instances_after=len(survivors),
        removed=decisions,
        source_to_new_instance_id={str(i): compact.get(i, 0) for i in by_id},
        point_geometry_preserved=True,
        deleted_geometry_points=0,
        reassignment="only inside surviving boxes and within transfer distance of their original surfaces",
        working_points_unassigned=int(np.count_nonzero((ids > 0) & (new_ids == 0))),
    )
    return new_ids, [by_id[i] for i in survivors], report
