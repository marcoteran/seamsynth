"""Hash-pinned files inside an external model package.

Pickle-based formats (joblib) execute code while loading. A file is therefore opened only
after its SHA-256 matches the value in the model card, and only from inside the package
directory. This prevents silent substitution; it is no defence against a malicious
package whose card was written for it, so load packages only from trusted sources.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from pydantic import Field, field_validator

from thesisim.core.config import ConfigModel
from thesisim.core.errors import ModelLoadError
from thesisim.models.sensor_log import sha256_file


class ArtifactRef(ConfigModel):
    """Relative POSIX path inside the package and its expected SHA-256."""

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("path")
    @classmethod
    def relative(cls, value: str) -> str:
        """Reject absolute paths, drive letters, backslashes and parent traversal."""
        pure = PurePosixPath(value)
        if pure.is_absolute() or ".." in pure.parts or "\\" in value or ":" in value:
            raise ValueError("Artifact paths must be relative POSIX paths inside the package")
        return value

    def resolve(self, package: Path) -> Path:
        """Return the verified file path, or raise before anything reads its content."""
        root = package.resolve()
        path = (root / self.path).resolve()
        if not path.is_relative_to(root):
            raise ModelLoadError(f"{self.path} escapes the model package")
        if not path.is_file():
            raise ModelLoadError(f"{path} is missing")
        actual = sha256_file(path)
        if actual != self.sha256:
            raise ModelLoadError(f"{path}: SHA-256 {actual} does not match the model card")
        return path
