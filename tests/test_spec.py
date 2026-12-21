import copy
import json

import pytest
import yaml
from pydantic import ValidationError

from architectworks.spec import load_spec
from architectworks.spec.model import BuildingSpec, json_schema
from tests.conftest import EXAMPLE, ROOT


def raw():
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def test_example_spec_loads(spec):
    assert spec.building.code == "EH"
    assert spec.levels["t_o_ring_bedroom"].elev == 110 * 12 + 9
    assert spec.elements[0].plan.side == 8 * 12 + 10


def test_a_key_given_twice_is_refused(tmp_path):
    # plain YAML would keep the last section and drop the first in silence
    twice = tmp_path / "house.yaml"
    twice.write_text(EXAMPLE.read_text(encoding="utf-8") + "\nunits: metric\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="'units' is given twice"):
        load_spec(twice)


def test_every_value_has_a_source(spec):
    for name, lv in spec.levels.items():
        assert lv.src.basis
    for name, c in spec.types.components.items():
        assert c.src.basis, name
    assert spec.elements[0].plan.src.basis == "dimensioned"


def test_confidence_defaults_follow_basis(spec):
    assert spec.types.components["skylight_dome"].src.confidence == "low"  # measured
    assert spec.levels["ff_bedroom"].src.confidence == "high"  # dimensioned


def test_unknown_reference_is_reported():
    data = raw()
    data["elements"][0]["header"]["top"] = "no_such_level"
    with pytest.raises(ValidationError, match="unknown level 'no_such_level'"):
        BuildingSpec.model_validate(data)


def test_wrong_type_kind_is_reported():
    data = raw()
    data["elements"][0]["columns"]["type"] = "header_6x6"
    with pytest.raises(ValidationError, match="is a beam, expected a column"):
        BuildingSpec.model_validate(data)


def test_unitless_length_is_rejected():
    data = raw()
    data["elements"][0]["plan"]["side"] = 106
    with pytest.raises(ValidationError, match="has no unit"):
        BuildingSpec.model_validate(data)


def test_unknown_field_is_rejected():
    data = raw()
    data["elements"][0]["colour"] = "red"
    with pytest.raises(ValidationError):
        BuildingSpec.model_validate(data)


def test_glazed_sides_must_be_contiguous():
    data = copy.deepcopy(raw())
    data["elements"][0]["glazed_sides"] = [0, 2]
    with pytest.raises(ValidationError, match="contiguous"):
        BuildingSpec.model_validate(data)


def test_json_schema_is_generated():
    schema = json_schema()
    assert "BuildingSpec" in schema.get("title", "") or "properties" in schema
    assert "elements" in schema["properties"]


def test_the_published_schema_is_current():
    """schema/building-spec.schema.json is what `aw schema` prints."""
    assert json.loads((ROOT / "schema" / "building-spec.schema.json").read_text()) == json.loads(json.dumps(json_schema()))
