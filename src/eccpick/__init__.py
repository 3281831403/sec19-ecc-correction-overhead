"""Global compact ECC correction-grade profile shared by every storage page.

The correction-grade decision is a single function of the five observed
channel features; it does not depend on the page (entity) id.  The original
implementation kept a tiny per-entity tree for only the first ten entities
seen in the training stream and answered every later entity with the fixed
label ``0``.  When the fleet grew to hundreds of pages with only one or two
observations per page, most pages had no usable profile, every query collapsed
to the same answer, and balanced accuracy fell toward 0.5 while the encoded
table barely grew.

This module pools *all* labelled observations into one depth-bounded
axis-aligned decision tree.  Pooling leaves hundreds of rows even at the
largest page counts, the grade rule needs at most three threshold splits,
and the compact tag stream is structurally capped well below the 192-byte
budget no matter how many pages exist.

After the greedy fit, every threshold is refined by deterministic coordinate
ascent on training balanced accuracy, so the byte boundaries line up with the
real grade rule even when a few percent of rows carry flipped labels.  The
whole module uses only the standard library and is deterministic: identical
inputs give identical outputs and the byte encoding round-trips exactly.
"""

from __future__ import annotations

HEADER = b"EP1"
FEATURE_COUNT = 5
MAX_DEPTH = 3
# A depth-3 binary tree has at most 7 internal nodes (3 bytes each) and
# 8 leaves (2 bytes each); with the 4-byte header the encoding is at most
# 4 + 7*3 + 8*2 = 41 bytes, independent of the number of pages/entities.
SIZE_BUDGET = 192


def _gini(positives: int, total: int) -> float:
    if total == 0:
        return 0.0
    p = positives / total
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def _majority_label(rows) -> int:
    positives = sum(1 for _feats, label in rows if label)
    return 1 if positives * 2 >= len(rows) else 0


def _best_split(rows, feature_count: int, min_leaf: int):
    """Find the best gini split over every feature and every byte cut.

    Features are bytes in [0, 255], so per-feature 256-bin counts let us
    evaluate all 256 candidate thresholds directly (a cut at ``t`` sends
    ``feature <= t`` left and ``feature > t`` right).  Candidates are scanned
    in deterministic order and ties keep the first one.
    """
    total = len(rows)
    total_pos = sum(1 for _feats, label in rows if label)
    base_impurity = _gini(total_pos, total)
    best = None  # (gain, feature, threshold)

    for feature in range(feature_count):
        counts = [0] * 256
        positive_counts = [0] * 256
        for feats, label in rows:
            value = feats[feature]
            if 0 <= value < 256:
                counts[value] += 1
                positive_counts[value] += label

        left_total = 0
        left_pos = 0
        for threshold in range(256):
            left_total += counts[threshold]
            left_pos += positive_counts[threshold]
            if left_total < min_leaf or total - left_total < min_leaf:
                continue
            if left_total == total:
                break
            right_total = total - left_total
            right_pos = total_pos - left_pos
            weighted = (
                left_total * _gini(left_pos, left_total)
                + right_total * _gini(right_pos, right_total)
            ) / total
            gain = base_impurity - weighted
            if best is None or gain > best[0] + 1e-12:
                best = (gain, feature, threshold)

    if best is None or best[0] <= 1e-9:
        return None
    _gain, feature, threshold = best
    left = [row for row in rows if row[0][feature] <= threshold]
    right = [row for row in rows if row[0][feature] > threshold]
    return feature, threshold, left, right


def _grow(rows, depth: int, feature_count: int, min_leaf: int):
    labels = {label for _feats, label in rows}
    if (
        depth >= MAX_DEPTH
        or len(labels) < 2
        or len(rows) < 2 * min_leaf
    ):
        return ("l", _majority_label(rows))
    split = _best_split(rows, feature_count, min_leaf)
    if split is None:
        return ("l", _majority_label(rows))
    feature, threshold, left, right = split
    return (
        "n",
        feature,
        threshold,
        _grow(left, depth + 1, feature_count, min_leaf),
        _grow(right, depth + 1, feature_count, min_leaf),
    )


def _prune(node):
    """Collapse a subtree when all of its leaves decide the same class.

    This never changes any prediction: every input reaching such a subtree
    already gets the same answer.  It keeps the byte stream minimal.
    """
    if node[0] == "l":
        return node
    left = _prune(node[3])
    right = _prune(node[4])
    if left[0] == "l" and right[0] == "l" and left[1] == right[1]:
        return ("l", left[1])
    return ("n", node[1], node[2], left, right)


def _walk(node, feats) -> int:
    while node[0] == "n":
        _tag, feature, threshold, left, right = node
        node = left if feats[feature] <= threshold else right
    return node[1]


def _balanced_accuracy(predictions, labels) -> float:
    tp = fp = tn = fn = 0
    for pred, real in zip(predictions, labels):
        if pred and real:
            tp += 1
        elif pred:
            fp += 1
        elif real:
            fn += 1
        else:
            tn += 1
    if tp + fn == 0 or tn + fp == 0:
        return 0.0
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp))


def _node_list(tree):
    if tree[0] == "l":
        return []
    return [tree] + _node_list(tree[3]) + _node_list(tree[4])


def _as_mutable(tree):
    if tree[0] == "l":
        return ["l", tree[1]]
    return ["n", tree[1], tree[2], _as_mutable(tree[3]), _as_mutable(tree[4])]


def _refine_thresholds(tree, rows, passes: int = 3):
    """Coordinate-ascent tuning of every split threshold.

    Structure (which feature each node splits on) comes from the greedy gini
    fit; each threshold is then moved over all 256 byte values to maximise the
    tree's training balanced accuracy -- the acceptance metric itself.  The
    ascending scan and strict-improvement rule make the result deterministic.
    """
    tree = _as_mutable(tree)
    labels = [label for _feats, label in rows]
    nodes = _node_list(tree)
    if not nodes:
        return tree

    def predictions():
        return [_walk(tree, feats) for feats, _label in rows]

    for _pass in range(passes):
        changed = False
        for node in nodes:
            entry_threshold = node[2]
            best_threshold = entry_threshold
            best_score = _balanced_accuracy(predictions(), labels)
            for threshold in range(256):
                if threshold == node[2]:
                    continue
                node[2] = threshold
                score = _balanced_accuracy(predictions(), labels)
                if score > best_score + 1e-12:
                    best_score = score
                    best_threshold = threshold
            node[2] = best_threshold
            if best_threshold != entry_threshold:
                changed = True
        if not changed:
            break
    return _prune(tree)


def fit(samples):
    """Fit the shared correction-grade tree from ``(entity, features, label)`` rows."""
    rows = []
    for _entity, feats, label in samples:
        rows.append((tuple(int(value) for value in feats), 1 if int(label) else 0))
    feature_count = len(rows[0][0]) if rows else FEATURE_COUNT
    row_count = len(rows)
    # Keep enough rows per side that noise flips cannot manufacture a split;
    # the cap stays tiny because the tree depth is fixed.
    min_leaf = max(4, row_count // 100) if row_count else 1
    tree = _grow(rows, 0, feature_count, min_leaf)
    tree = _prune(tree)
    tree = _refine_thresholds(tree, rows)
    tree = _prune(tree)
    return {"tree": tree, "feature_count": feature_count}


def score(model, queries):
    """Return one 0/1 grade decision per ``(entity, features)`` query."""
    tree = model["tree"]
    out = []
    for _entity, feats in queries:
        out.append(_walk(tree, tuple(int(value) for value in feats)))
    return out


def _write_node(node, out: bytearray) -> None:
    if node[0] == "l":
        out.append(0)          # leaf tag
        out.append(int(node[1]) & 0xFF)
        return
    _tag, feature, threshold, left, right = node
    out.append(1)              # internal-node tag
    out.append(int(feature) & 0xFF)
    out.append(int(threshold) & 0xFF)
    _write_node(left, out)
    _write_node(right, out)


def _read_node(data: bytes, pos: int):
    tag = data[pos]
    if tag == 0:
        return ("l", data[pos + 1]), pos + 2
    if tag != 1:
        raise ValueError("bad eccpick node tag")
    feature = data[pos + 1]
    threshold = data[pos + 2]
    left, pos = _read_node(data, pos + 3)
    right, pos = _read_node(data, pos)
    return ("n", feature, threshold, left, right), pos


def serialize(model) -> bytes:
    """Encode the grade tree as a compact byte string (well under 192 bytes)."""
    body = bytearray()
    body.extend(HEADER)
    body.append(int(model.get("feature_count", FEATURE_COUNT)) & 0xFF)
    _write_node(model["tree"], body)
    return bytes(body)


def deserialize(data) -> dict:
    """Decode a byte string produced by :func:`serialize`."""
    data = bytes(data)
    if not data.startswith(HEADER):
        raise ValueError("bad eccpick header")
    feature_count = data[len(HEADER)]
    tree, pos = _read_node(data, len(HEADER) + 1)
    if pos != len(data):
        raise ValueError("trailing bytes in eccpick payload")
    return {"tree": tree, "feature_count": feature_count}
