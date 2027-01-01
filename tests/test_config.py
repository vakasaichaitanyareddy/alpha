import json

import pytest

import config


def _write_class_files(tmp_path, classes):
    classes_json = tmp_path / "classes.json"
    classes_txt = tmp_path / "classes.txt"
    classes_json.write_text(
        json.dumps(
            {
                "classes": classes,
                "name_to_id": {name: index for index, name in enumerate(classes)},
                "id_to_name": {str(index): name for index, name in enumerate(classes)},
            }
        ),
        encoding="utf-8",
    )
    classes_txt.write_text("\n".join(classes) + "\n", encoding="utf-8")
    return classes_json, classes_txt


def test_load_canonical_classes_returns_order_and_fingerprint(tmp_path):
    names = ["A", "B", "space"]
    json_path, txt_path = _write_class_files(tmp_path, names)

    loaded, fingerprint = config.load_canonical_classes(json_path, txt_path)

    assert loaded == names
    assert fingerprint == config.compute_classes_sha256(names)
    assert fingerprint != config.compute_classes_sha256(list(reversed(names)))


def test_load_canonical_classes_rejects_text_order_drift(tmp_path):
    json_path, txt_path = _write_class_files(tmp_path, ["A", "B"])
    txt_path.write_text("B\nA\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Class-order drift"):
        config.load_canonical_classes(json_path, txt_path)


def test_load_canonical_classes_rejects_incorrect_index_mapping(tmp_path):
    json_path, txt_path = _write_class_files(tmp_path, ["A", "B"])
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data["name_to_id"]["B"] = 0
    json_path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="name_to_id mismatch"):
        config.load_canonical_classes(json_path, txt_path)
