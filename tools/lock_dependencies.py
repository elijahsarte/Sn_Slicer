"""Record the installed dependency closure, excluding unrelated environment tools."""
from importlib.metadata import distribution
from pathlib import Path
import tomllib

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

root = Path(__file__).resolve().parents[1]
project = tomllib.loads((root/"pyproject.toml").read_text(encoding="utf-8"))["project"]
queue = [Requirement(x) for x in project["dependencies"]+project["optional-dependencies"]["cad"]+project["optional-dependencies"]["test"]]
locked = {}
while queue:
    requirement = queue.pop()
    key = canonicalize_name(requirement.name)
    if key in locked:
        continue
    package = distribution(requirement.name)
    locked[key] = package.version
    extras = {"", *requirement.extras}
    for dependency in package.requires or []:
        child = Requirement(dependency)
        if child.marker is None or any(child.marker.evaluate({"extra": extra}) for extra in extras):
            queue.append(child)
text = "# Tested Windows / Python 3.12 environment, including CAD import and tests.\n# Install this, then: python -m pip install --no-deps -e .\n"
text += "\n".join(f"{name}=={version}" for name, version in sorted(locked.items()))+"\n"
(root/"requirements-tested.txt").write_text(text, encoding="utf-8")
print(f"Recorded {len(locked)} installed dependencies")
