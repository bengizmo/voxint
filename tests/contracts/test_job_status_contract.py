"""The console's ``JobStatus`` union matches the server's job-status enums.

``frontend/src/lib/enrichment-polling.ts`` types ``jobStatus`` as a union of
string literals so the compiler rejects a wrong-case comparison (the console
once compared against ``"FAILED"`` while the server sends ``"failed"``, so a
failed job looked stuck or done). The union has to hold exactly the values of
``TranslationJobStatus`` and ``RunAssetJobStatus``, which must agree with each
other because both feed the same ``jobStatus`` field.
"""

import re

from tests.contracts.conftest import REPO_ROOT
from voxint.db.models import RunAssetJobStatus, TranslationJobStatus

_TS_SOURCE = REPO_ROOT / "frontend" / "src" / "lib" / "enrichment-polling.ts"


def _ts_job_status_union() -> set[str]:
    source = _TS_SOURCE.read_text(encoding="utf-8")
    match = re.search(r"export type JobStatus\s*=([^;]*);", source)
    assert match is not None, "JobStatus union missing from enrichment-polling.ts"
    body = match.group(1)
    members = re.findall(r'"([^"]*)"', body)
    # Only string literals joined by "|": no widening to `string`.
    assert re.sub(r'"[^"]*"|\|', "", body).strip() == "", body
    assert len(members) == len(set(members)), members
    return set(members)


def test_enums_agree() -> None:
    assert {s.value for s in RunAssetJobStatus} == {s.value for s in TranslationJobStatus}


def test_ts_union_matches_enum_values() -> None:
    assert _ts_job_status_union() == {s.value for s in TranslationJobStatus}
    assert _ts_job_status_union() == {s.value for s in RunAssetJobStatus}
