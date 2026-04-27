"""Exam prep plan generator.

Takes a course + topic, searches that course's synced materials, and
returns a structured study plan response. Used by Quiz_Master's
EXAM PREP sub-mode.
"""

from cs_navigator_unified.tools.material_search import search_course_materials


def generate_exam_prep_plan(
    course_id: str,
    exam_topic: str,
    course_name: str | None = None,
) -> dict:
    """Search course materials for an exam topic and build a study plan.

    Args:
        course_id: The Canvas course ID whose datastore to search.
        exam_topic: The topic or exam name to prepare for (e.g. "hash tables").
        course_name: Optional human-friendly name (e.g. "COSC 251"). Used in
            the response message. Defaults to "Course <course_id>" if not
            provided.

    Returns:
        A dict with a `status` field. On `"ok"`, includes course_name,
        exam_topic, materials_found, relevant_materials, and a guidance
        message. On `"not_synced"`, includes a message telling the student
        to sync first. Other statuses pass through from search_course_materials.
    """
    effective_name = course_name or f"Course {course_id}"

    search_result = search_course_materials(exam_topic, course_id)

    if search_result.get("status") == "not_synced":
        return {
            "status": "not_synced",
            "message": (
                f"Course materials for {effective_name} haven't been synced yet. "
                "Sync first to enable exam prep."
            ),
        }

    if search_result.get("status") != "ok":
        return search_result

    return {
        "status": "ok",
        "course_name": effective_name,
        "exam_topic": exam_topic,
        "materials_found": search_result.get("result_count", 0),
        "relevant_materials": search_result.get("results", []),
        "message": (
            f"Found {search_result.get('result_count', 0)} relevant materials for "
            f"'{exam_topic}' in {effective_name}. Use these to generate practice "
            f"questions and a study plan."
        ),
    }
