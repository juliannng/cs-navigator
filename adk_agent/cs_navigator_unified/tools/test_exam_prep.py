"""Unit tests for the exam prep plan tool."""

from unittest.mock import patch


def test_generate_exam_prep_plan_returns_not_synced_when_materials_missing():
    fake_search_result = {
        "status": "not_synced",
        "message": "Course 12345 materials haven't been synced yet.",
        "results": [],
        "result_count": 0,
    }
    with patch(
        "cs_navigator_unified.tools.exam_prep.search_course_materials",
        return_value=fake_search_result,
    ):
        from cs_navigator_unified.tools.exam_prep import generate_exam_prep_plan
        result = generate_exam_prep_plan(course_id="12345", exam_topic="hash tables")

    assert result["status"] == "not_synced"
    assert "hasn't been synced" in result["message"] or "haven't been synced" in result["message"]


def test_generate_exam_prep_plan_returns_plan_with_materials():
    fake_search_result = {
        "status": "ok",
        "results": [
            {"title": "Week 5 slides", "snippets": ["hash tables intro"], "extractive_answers": []},
            {"title": "Week 6 slides", "snippets": ["collision resolution"], "extractive_answers": []},
        ],
        "result_count": 2,
    }
    with patch(
        "cs_navigator_unified.tools.exam_prep.search_course_materials",
        return_value=fake_search_result,
    ):
        from cs_navigator_unified.tools.exam_prep import generate_exam_prep_plan
        result = generate_exam_prep_plan(
            course_id="12345", exam_topic="hash tables", course_name="COSC 251"
        )

    assert result["status"] == "ok"
    assert result["course_name"] == "COSC 251"
    assert result["exam_topic"] == "hash tables"
    assert result["materials_found"] == 2
    assert len(result["relevant_materials"]) == 2
    assert "COSC 251" in result["message"]


def test_generate_exam_prep_plan_defaults_course_name_when_absent():
    fake_search_result = {
        "status": "ok",
        "results": [],
        "result_count": 0,
    }
    with patch(
        "cs_navigator_unified.tools.exam_prep.search_course_materials",
        return_value=fake_search_result,
    ):
        from cs_navigator_unified.tools.exam_prep import generate_exam_prep_plan
        result = generate_exam_prep_plan(course_id="99999", exam_topic="anything")

    assert result["course_name"] == "Course 99999"
