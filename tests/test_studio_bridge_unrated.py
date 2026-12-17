"""A report without a score is not given a rating by the server's Studio builder."""
from traffic_conflict.server.studio_bridge import (
    convert_video_report_to_studio_dashboard,
)


def test_a_report_without_a_score_is_not_rated():
    run = convert_video_report_to_studio_dashboard({"job_id": "s"})["compare"]["runs"][0]
    assert run["rating"] == "NOT RATED" and run["peak_risk"] is None
