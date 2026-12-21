from pathlib import Path

import yaml

from architectworks.spec.model import BuildingSpec


class _Loader(yaml.SafeLoader):
    """Safe YAML that refuses a key given twice in one mapping: plain YAML
    keeps the last and drops the first without a word."""

    def construct_mapping(self, node, deep=False):
        seen = {}
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:merge":
                continue
            name = self.construct_object(key, deep=True)
            if name in seen:
                raise yaml.constructor.ConstructorError("while reading a mapping", node.start_mark, f"{name!r} is given twice, first on line {seen[name]}", key.start_mark)
            seen[name] = key.start_mark.line + 1
        return super().construct_mapping(node, deep)


def load_spec(path: str | Path) -> BuildingSpec:
    """Read and validate a Building Spec YAML file."""
    data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_Loader)
    return BuildingSpec.model_validate(data)


__all__ = ["BuildingSpec", "load_spec"]
