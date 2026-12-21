"""Regression cases discovered during the requested independent M0 review."""

import pytest
from pydantic import ValidationError

from thesisim.core.config import ProjectConfig


@pytest.mark.parametrize("version", [True, 1.0, "1"])
def test_python_api_rejects_noninteger_schema_version(version: object) -> None:
    with pytest.raises(ValidationError, match="schema_version"):
        ProjectConfig.model_validate({"schema_version": version})
