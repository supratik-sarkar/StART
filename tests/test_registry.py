import pytest

from start.registry import get_test, list_families, list_tests


def test_builtin_tests_registered():
    ids = {s.test_id for s in list_tests()}
    assert "preprocessing.missingness" in ids
    assert "supervised.discrimination" in ids
    assert "xai.importance_stability" in ids
    assert "genai.citation_coverage" in ids


def test_families_present():
    families = list_families()
    assert {"preprocessing", "supervised", "xai", "genai"} <= set(families)


def test_unknown_test_raises():
    with pytest.raises(KeyError):
        get_test("does.not.exist")


def test_the_list_does_not_depend_on_the_name_of_the_caller():
    code = "from start.registry import list_tests\nnames = [t.test_id for t in list_tests()]"
    found = []
    for filename in ("plain.py", "recommender_phase3.py"):
        scope: dict = {}
        exec(compile(code, filename, "exec"), scope)
        found.append(scope["names"])
    assert found[0] == found[1]


def test_recommender_checks_are_listed_only_on_request():
    usual, everything = list_tests(), list_tests(include_recommender=True)
    extra = {t.test_id for t in everything} - {t.test_id for t in usual}
    assert extra == {t.test_id for t in list_tests("recommender")}
    assert len(extra) == 7
