import io
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def frontend():
    with patch("requests.get") as get:
        get.return_value.json.return_value = ["txt"]
        import frontend.app as module
    return module


def test_stats_rows_have_download_buttons_using_file_store_ids(frontend):
    html = frontend.render_stats_table(
        [
            {"file_id": 42, "app_state_id": 99, "file_name": "notes.txt"},
            {"file_id": 43, "app_state_id": 100, "file_name": "notes.txt"},
            {"file_id": None, "file_name": "missing.txt"},
        ]
    )
    assert 'data-file-id="42"' in html
    assert 'data-file-id="43"' in html
    assert 'data-file-id="99"' not in html
    assert html.count(">Download</button>") == 2
    assert "disabled>Unavailable</button>" in html


def test_stats_table_escapes_file_names_and_errors(frontend):
    html = frontend.render_stats_table(
        [
            {
                "file_id": 1,
                "file_name": '<script>alert("x")</script>.txt',
                "error_message": "<img src=x onerror=alert(1)>",
                "status": "<svg onload=alert(1)>",
            }
        ]
    )
    assert "<script>" not in html
    assert "<img" not in html
    assert "<svg" not in html
    assert "&lt;script&gt;" in html


def test_stats_refresh_renders_table_and_empty_state(frontend):
    response = Mock(status_code=200)
    response.json.return_value = []
    with patch.object(frontend.requests, "get", return_value=response):
        result = frontend.load_stats()
    assert len(result) == len(frontend.stats_outputs) == 5
    assert result[0] == "Total: 0"
    assert "No files uploaded yet." in result[4]


def test_row_download_serves_backend_file_through_frontend(frontend):
    table = frontend.stats_outputs[-1]
    response = Mock(
        status_code=200,
        headers={"Content-Disposition": 'inline; filename="notes.txt"'},
        raw=io.BytesIO(b"downloaded content"),
    )
    with TestClient(frontend.demo.app) as client:
        with patch.object(frontend.requests, "get", return_value=response) as get:
            result = client.post(
                "/gradio_api/component_server",
                json={
                    "component_id": table._id,
                    "fn_name": "prepare_stats_download",
                    "data": 42,
                    "session_hash": "stats-download-test",
                },
            )
        assert result.status_code == 200
        get.assert_called_once_with(
            f"{frontend.BACKEND_URL}/file/42",
            timeout=frontend.REQUEST_TIMEOUT,
            stream=True,
        )
        download = client.get(result.json()["url"])
        assert download.status_code == 200
        assert download.content == b"downloaded content"
