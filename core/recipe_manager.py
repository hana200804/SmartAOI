"""Load, version, and archive inspection recipes."""

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from core.errors import RecipeError
from core.recipe import Recipe

_RECIPE_NAME = re.compile(r"[\w][\w.-]*")
_VERSION = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_RECIPE_LOCK = RLock()


def _version_parts(version: str) -> tuple[int, int, int]:
    match = _VERSION.fullmatch(version)
    if match is None:
        raise RecipeError(f"Invalid semantic version: {version!r}")
    return int(match[1]), int(match[2]), int(match[3])


def _bump(version: tuple[int, int, int], level: Literal["patch", "minor", "major"]) -> str:
    major, minor, patch = version
    match level:
        case "patch":
            return f"{major}.{minor}.{patch + 1}"
        case "minor":
            return f"{major}.{minor + 1}.0"
        case "major":
            return f"{major + 1}.0.0"
        case _:
            raise RecipeError(f"Invalid version bump: {level!r}")


def config_hash(recipe: Recipe) -> str:
    data = recipe.model_dump(mode="json")
    if not recipe.rules.per_source_fail_confidence:
        # Preserve the inspection configuration identity of recipes without overrides.
        del data["rules"]["per_source_fail_confidence"]
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def validate_paths(recipe: Recipe, root: Path) -> list[str]:
    paths = [
        ("golden_image", recipe.golden_image, Path.is_file),
        ("golden_library", recipe.golden_library, Path.is_dir),
        ("detector_model", recipe.inspectors.detector_model, Path.is_file),
        ("anomaly_model", recipe.inspectors.anomaly_model, Path.is_file),
    ]
    return [
        f"{key}: expected {'directory' if key == 'golden_library' else 'file'} at {root / path}"
        for key, path, exists in paths
        if path and not exists(root / path)
    ]


class RecipeManager:
    def __init__(
        self, recipes_dir: Path, audit: Callable[[str, str, dict[str, Any]], None] | None = None
    ) -> None:
        self.recipes_dir = recipes_dir
        self._audit = audit

    def _path(self, name: str) -> Path:
        if _RECIPE_NAME.fullmatch(name) is None or name.endswith("."):
            raise RecipeError(f"Invalid recipe name: {name!r}")
        return self.recipes_dir / f"{name}.yaml"

    def list(self) -> list[str]:
        return sorted(path.stem for path in self.recipes_dir.glob("*.yaml") if path.is_file())

    def load(self, name: str) -> Recipe:
        try:
            path = self._path(name)
            recipe = Recipe.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
            if recipe.name != name:
                raise RecipeError(f"Recipe name {recipe.name!r} does not match {name!r}.")
            _version_parts(recipe.version)
            return recipe
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise RecipeError(f"Cannot load recipe {name!r}: {exc}") from exc

    def _archive(self, path: Path, version: str) -> None:
        archive = self.recipes_dir / ".history" / path.stem / f"{version}.yaml"
        archive.parent.mkdir(parents=True, exist_ok=True)
        try:
            archive.hardlink_to(path)
        except FileExistsError as exc:
            if archive.read_bytes() != path.read_bytes():
                raise RecipeError(
                    f"History already contains different content for {path.stem} {version}."
                ) from exc

    def _record(self, action: str, actor: str, old: Recipe | None, new: Recipe | None) -> None:
        if self._audit is None:
            return
        recipe = new or old
        assert recipe is not None
        before = old.model_dump(mode="json") if old else {}
        after = new.model_dump(mode="json") if new else {}
        self._audit(
            actor,
            action,
            {
                "name": recipe.name,
                "old_version": old.version if old else None,
                "new_version": new.version if new else None,
                "diff": {
                    key: {"old": before.get(key), "new": after.get(key)}
                    for key in sorted(before.keys() | after.keys())
                    if (key in before) != (key in after) or before.get(key) != after.get(key)
                },
            },
        )

    def save(self, recipe: Recipe, actor: str, bump: Literal["patch", "minor", "major"] = "patch") -> Recipe:
        path = self._path(recipe.name)
        temporary: Path | None = None
        with _RECIPE_LOCK:
            try:
                old = self.load(recipe.name) if path.exists() else None
                history_dir = self.recipes_dir / ".history" / recipe.name
                archived_versions = [_version_parts(item.stem) for item in history_dir.glob("*.yaml")]
                if old is not None:
                    archived_versions.append(_version_parts(old.version))
                data = recipe.model_dump(mode="json")
                _version_parts(recipe.version)
                if archived_versions:
                    data["version"] = _bump(max(archived_versions), bump)
                new = Recipe.model_validate(data)
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
                ) as stream:
                    temporary = Path(stream.name)
                    yaml.safe_dump(data, stream, sort_keys=False, allow_unicode=True)
                if old is not None:
                    self._archive(path, old.version)
                temporary.replace(path)
            except (OSError, ValidationError, yaml.YAMLError) as exc:
                raise RecipeError(f"Cannot save recipe {recipe.name!r}: {exc}") from exc
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            self._record("save", actor, old, new)
        return new

    def delete(self, name: str, actor: str) -> None:
        path = self._path(name)
        with _RECIPE_LOCK:
            old = self.load(name)
            try:
                self._archive(path, old.version)
                path.unlink()
            except OSError as exc:
                raise RecipeError(f"Cannot delete recipe {name!r}: {exc}") from exc
            self._record("delete", actor, old, None)

    config_hash = staticmethod(config_hash)
    validate_paths = staticmethod(validate_paths)
