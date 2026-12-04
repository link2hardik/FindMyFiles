import gradio as gr
import math
import os
import re
import shutil
import tempfile
from html import escape
from contextlib import ExitStack
from datetime import datetime

import requests
from gradio import processing_utils

BACKEND_URL = os.getenv("FINDMYFILES_BACKEND_URL", "http://127.0.0.1:8000")

REQUEST_TIMEOUT = (10, 300)
PAGE_SIZE = 10
ID = os.getenv("USER_ID", "admin")
PASSWORD = os.getenv("PASSWORD", "123")

STATUS_STYLES = {
    "Storage Complete": "#1f6feb",
    "Ingestion Complete": "#1f6feb",
    "Chunking Complete": "#1f6feb",
    "Embedding Complete": "#1f6feb",
    "Ingestion Successful": "#2da44e",
    "Ingestion Failed": "#cf222e",
}


def get_formats():
    try:
        response = requests.get(f"{BACKEND_URL}/formats", timeout=(5, 15))
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return []


def extract_error(response):
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict) and payload.get("detail"):
        return str(payload["detail"])
    return f"HTTP {response.status_code}"


def render_formats(formats):
    if not formats:
        return "Could not load supported formats from the backend (is it running?)."
    return "Supported formats: " + ", ".join(formats)


def upload_files(file_paths, use_api=False):
    with ExitStack() as stack:
        files = [
            (
                "files",
                (
                    os.path.basename(file_path),
                    stack.enter_context(open(file_path, "rb")),
                    "application/octet-stream",
                ),
            )
            for file_path in file_paths
        ]
        return requests.post(
            url=f"{BACKEND_URL}/upload/batch/",
            params={"use_api": use_api},
            files=files,
            timeout=REQUEST_TIMEOUT,
        )


def ingest_files(file_paths, use_api=False):
    if not file_paths:
        raise gr.Error("Please select files to upload.")

    try:
        response = upload_files(file_paths, use_api=use_api)
    except (OSError, requests.RequestException) as e:
        raise gr.Error(f"Upload failed: {e}") from e
    if response.status_code != 200:
        raise gr.Error(f"Upload failed: {extract_error(response)}")

    try:
        payload = response.json()
        results = payload["files"]
        if not isinstance(results, list):
            raise ValueError("Expected a list of files")
        errors = [
            f"{result['file_name']}: {result.get('error') or 'Upload failed'}"
            for result in results
            if result["status"] != "queued"
        ]
    except (ValueError, KeyError, TypeError) as e:
        raise gr.Error("Unexpected upload response from backend.") from e

    if errors:
        gr.Warning("\n".join(errors))
    gr.Info("Upload complete. Open Stats to view ingestion status.")


def build_ingest_tab():
    with gr.Tab("Ingest"):
        gr.Markdown(
            "## Ingest files\n"
            "Select one or more files to upload. View ingestion status on the Stats tab."
        )
        gr.Markdown(value=render_formats(get_formats()))
        file_input = gr.File(
            label="Files to ingest", type="filepath", file_count="multiple"
        )
        use_api_input = gr.Checkbox(
            label="Use API extraction",
            value=False,
            info=(
                "Send images and audio to the configured API for image descriptions "
                "and audio transcription. Unchecked uses local OCR and transcription. "
                "Text and PDF extraction are unchanged."
            ),
        )
        upload_button = gr.Button("Upload & Ingest", variant="primary")
        upload_button.click(
            ingest_files, inputs=[file_input, use_api_input], outputs=[]
        )


def format_ts(ts):
    if not ts:
        return ""
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")
    except (ValueError, TypeError):
        return ""


def format_size(size):
    if not size:
        return ""
    size = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def get_file_metadata_map():
    try:
        response = requests.get(f"{BACKEND_URL}/files/", timeout=(5, 15))
        response.raise_for_status()
    except requests.RequestException:
        return {}
    return {
        row["file_id"]: row for row in response.json() if row.get("file_id") is not None
    }


def slice_chunks_page(results, page):
    total_pages = max(1, math.ceil(len(results) / PAGE_SIZE))
    page = max(1, min(page, total_pages))
    start = (page - 1) * PAGE_SIZE
    slice_ = results[start : start + PAGE_SIZE]
    rows = [
        [
            hit["rank"],
            hit["file"]["file_name"],
            hit["score"],
            hit["distance"],
            format_ts(hit["file"].get("created_at_ts")),
            hit["chunk_text"],
        ]
        for hit in slice_
    ]
    return rows, page, total_pages


def search_files(query, k, date_from, date_to, selected_formats):
    if not query or not query.strip():
        raise gr.Error("Please enter a query.")
    if date_from and date_to and date_from > date_to:
        raise gr.Error("Date from must be before date to.")

    payload = {
        "q": query.strip(),
        "k": int(k),
        "extension": selected_formats or None,
        "date_from": date_from.isoformat() if date_from else None,
        "date_to": date_to.isoformat() if date_to else None,
    }

    try:
        response = requests.post(
            f"{BACKEND_URL}/search/", json=payload, timeout=REQUEST_TIMEOUT
        )
    except requests.RequestException as e:
        raise gr.Error(f"Search failed: {e}") from e
    if response.status_code != 200:
        raise gr.Error(f"Search failed: {extract_error(response)}")

    data = response.json()
    results = data.get("results", [])
    file_summary = data.get("files", [])

    filters = data.get("filters", {})
    filter_parts = []
    if filters.get("date_from"):
        filter_parts.append(f"from {filters['date_from'][:10]}")
    if filters.get("date_to"):
        filter_parts.append(f"to {filters['date_to'][:10]}")
    if filters.get("extension"):
        filter_parts.append(", ".join(filters["extension"]))
    filter_text = f" ({', '.join(filter_parts)})" if filter_parts else ""

    summary = (
        f"**Query:** `{data.get('query', '')}`   **Results:** {data.get('total_results', 0)}"
        f"{filter_text}"
    )

    metadata_map = get_file_metadata_map()
    file_rows = []
    download_choices = []
    seen_ids = set()
    for entry in file_summary:
        name = entry["file_name"]
        file_id = entry.get("file_id")
        meta = metadata_map.get(file_id, {}) if file_id is not None else {}
        if file_id is not None and file_id not in seen_ids:
            seen_ids.add(file_id)
            download_choices.append((name, file_id))
        file_rows.append(
            [
                name,
                meta.get("file_type") or "",
                format_size(meta.get("file_size")),
                entry["hit_count"],
                entry["best_score"],
            ]
        )

    rows, page, total_pages = slice_chunks_page(results, 1)

    return (
        summary,
        file_rows,
        gr.update(choices=download_choices, value=None),
        rows,
        f"Page {page} of {total_pages}",
        results,
        1,
    )


def go_to_page(results, page, delta):
    if not results:
        return [], "Page 1 of 1", 1
    rows, page, total_pages = slice_chunks_page(results, page + delta)
    return rows, f"Page {page} of {total_pages}", page


def next_page(results, page):
    return go_to_page(results, page, 1)


def prev_page(results, page):
    return go_to_page(results, page, -1)


def download_file(file_id):
    if not file_id:
        raise gr.Error("Select a file first.")
    try:
        response = requests.get(
            f"{BACKEND_URL}/file/{file_id}", timeout=REQUEST_TIMEOUT, stream=True
        )
    except requests.RequestException as e:
        raise gr.Error(f"Download failed: {e}") from e
    if response.status_code != 200:
        raise gr.Error(f"Download failed: {extract_error(response)}")

    match = re.search(
        r'filename="([^"]+)"', response.headers.get("Content-Disposition", "")
    )
    name = match.group(1) if match else "download.bin"
    fd, path = tempfile.mkstemp(prefix="findmyfiles_", suffix=os.path.splitext(name)[1])
    with os.fdopen(fd, "wb") as out:
        shutil.copyfileobj(response.raw, out)
    return path


def build_retrieve_tab():
    with gr.Tab("Retrieve"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("## Search your files")
                query = gr.Textbox(
                    label="Query",
                    lines=2,
                    placeholder="Natural language query, e.g. Q3 sales report",
                )
                k = gr.Slider(
                    label="Number of results (k)",
                    minimum=1,
                    maximum=100,
                    value=10,
                    step=1,
                )
                date_from = gr.DateTime(
                    label="Date from", include_time=False, type="datetime"
                )
                date_to = gr.DateTime(
                    label="Date to", include_time=False, type="datetime"
                )
                formats = gr.CheckboxGroup(
                    label="File formats",
                    choices=supported_formats,
                    value=supported_formats,
                )
                search_button = gr.Button("Search", variant="primary")
            with gr.Column(scale=2):
                summary_box = gr.Markdown("")
                files_table = gr.Dataframe(
                    label="Files",
                    headers=["File", "Type", "Size", "Hits", "Best Score"],
                    interactive=False,
                    wrap=True,
                )
                with gr.Row():
                    file_dropdown = gr.Dropdown(
                        label="Download a file", choices=[], interactive=True
                    )
                    download_button = gr.Button("Download")
                downloaded_file = gr.File(label="Downloaded file", interactive=False)
                gr.Markdown("### Matching chunks")
                chunks_table = gr.Dataframe(
                    label="Chunks",
                    headers=["Rank", "File", "Score", "Distance", "Added", "Context"],
                    interactive=False,
                    wrap=True,
                    max_height=400,
                )
                with gr.Row():
                    prev_button = gr.Button("Previous")
                    page_text = gr.Textbox(
                        value="", show_label=False, interactive=False
                    )
                    next_button = gr.Button("Next")

        results_state = gr.State([])
        page_state = gr.State(1)

        search_button.click(
            search_files,
            inputs=[query, k, date_from, date_to, formats],
            outputs=[
                summary_box,
                files_table,
                file_dropdown,
                chunks_table,
                page_text,
                results_state,
                page_state,
            ],
        )
        next_button.click(
            next_page,
            inputs=[results_state, page_state],
            outputs=[chunks_table, page_text, page_state],
        )
        prev_button.click(
            prev_page,
            inputs=[results_state, page_state],
            outputs=[chunks_table, page_text, page_state],
        )
        download_button.click(
            download_file, inputs=[file_dropdown], outputs=[downloaded_file]
        )


def format_timestamp(ts):
    if not ts:
        return ""
    return str(ts)[:16].replace("T", " ")


def colored_status(status):
    color = STATUS_STYLES.get(status)
    if not color:
        return escape(str(status or ""))
    return f"<span style='color:{color};font-weight:600'>{escape(status)}</span>"


def render_stats_table(rows):
    headers = [
        "File",
        "Type",
        "Size",
        "Status",
        "Error",
        "Time Taken (s)",
        "Added",
        "Last Updated",
        "Download",
    ]
    table_rows = []
    for row in rows:
        values = [
            row.get("file_name"),
            row.get("file_type"),
            format_size(row.get("file_size")),
            row.get("status"),
            row.get("error_message"),
            row.get("duration_seconds"),
            format_timestamp(row.get("add_timestamp")),
            format_timestamp(row.get("last_update_timestamp")),
        ]
        cells = [
            f"<td>{escape(str(value)) if value is not None else ''}</td>"
            for value in values
        ]
        cells[3] = f"<td>{colored_status(row.get('status'))}</td>"
        file_id = row.get("file_id")
        if file_id is None:
            cells.append('<td><button type="button" disabled>Unavailable</button></td>')
        else:
            cells.append(
                f'<td><button type="button" data-file-id="{int(file_id)}" '
                f'data-file-name="{escape(str(row.get("file_name") or "download.bin"), quote=True)}">Download</button></td>'
            )
        table_rows.append("<tr>" + "".join(cells) + "</tr>")
    if not table_rows:
        table_rows.append('<tr><td colspan="9">No files uploaded yet.</td></tr>')
    return (
        '<label>Filter files <input type="search" placeholder="Search files" aria-label="Filter files"></label>'
        '<p role="status" aria-live="polite"></p><div class="table-scroll"><table><thead><tr>'
        + "".join(f"<th scope='col'>{header}</th>" for header in headers)
        + "</tr></thead><tbody>"
        + "".join(table_rows)
        + "</tbody></table></div>"
    )


def load_stats():
    try:
        response = requests.get(f"{BACKEND_URL}/files/", timeout=(5, 15))
    except requests.RequestException as e:
        raise gr.Error(f"Failed to load stats: {e}") from e
    if response.status_code != 200:
        raise gr.Error(f"Failed to load stats: {extract_error(response)}")

    rows = response.json()
    rows.sort(key=lambda r: r.get("add_timestamp") or "", reverse=True)

    total = len(rows)
    successful = sum(1 for r in rows if r.get("status") == "Ingestion Successful")
    failed = sum(1 for r in rows if r.get("status") == "Ingestion Failed")
    in_progress = total - successful - failed

    return (
        f"Total: {total}",
        f"Successful: {successful}",
        f"Failed: {failed}",
        f"In progress: {in_progress}",
        render_stats_table(rows),
    )


def build_stats_tab():
    with gr.Tab("Stats") as stats_tab:
        with gr.Row():
            total_label = gr.Label("Total: 0")
            successful_label = gr.Label("Successful: 0")
            failed_label = gr.Label("Failed: 0")
            in_progress_label = gr.Label("In progress: 0")
        refresh_button = gr.Button("Refresh", variant="primary")

        def prepare_stats_download(file_id):
            path = download_file(int(file_id))
            try:
                return processing_utils.move_files_to_cache(
                    gr.FileData(path=path).model_dump(), stats_table, postprocess=True
                )
            finally:
                os.unlink(path)

        stats_table = gr.HTML(
            value=render_stats_table([]),
            label="Files",
            show_label=True,
            container=True,
            server_functions=[prepare_stats_download],
            css_template="""
                .table-scroll { overflow: auto; max-height: 500px; }
                table { width: 100%; border-collapse: collapse; }
                th, td { padding: 10px; text-align: left; border-bottom: 1px solid var(--border-color-primary); }
                th { white-space: nowrap; }
                td { overflow-wrap: anywhere; }
                button { padding: 6px 12px; border: 1px solid var(--border-color-primary); border-radius: 6px; cursor: pointer; }
                button:disabled { opacity: .5; cursor: default; }
                input { padding: 6px; border: 1px solid var(--border-color-primary); border-radius: 6px; }
            """,
            js_on_load="""
                element.addEventListener('input', (event) => {
                    if (!event.target.matches('input[type="search"]')) return;
                    const query = event.target.value.toLowerCase();
                    element.querySelectorAll('tbody tr').forEach(row => {
                        row.hidden = !row.textContent.toLowerCase().includes(query);
                    });
                });
                element.addEventListener('click', async (event) => {
                    const button = event.target.closest('button[data-file-id]');
                    if (!button || button.disabled) return;
                    const status = element.querySelector('[role="status"]');
                    button.disabled = true;
                    button.textContent = 'Downloading…';
                    status.textContent = '';
                    try {
                        const file = await server.prepare_stats_download(Number(button.dataset.fileId));
                        const link = document.createElement('a');
                        link.href = new URL(file.url.replace(/^\\//, ''), new URL('.', window.location.href)).href;
                        link.download = button.dataset.fileName;
                        element.appendChild(link);
                        link.click();
                        link.remove();
                    } catch (error) {
                        status.textContent = 'Download failed. Please try again.';
                    } finally {
                        button.disabled = false;
                        button.textContent = 'Download';
                    }
                });
            """,
        )
        outputs = [
            total_label,
            successful_label,
            failed_label,
            in_progress_label,
            stats_table,
        ]
        refresh_button.click(load_stats, outputs=outputs)
        stats_tab.select(load_stats, outputs=outputs)
        return outputs


supported_formats = get_formats()

with gr.Blocks(title="FindMyFiles") as demo:
    build_ingest_tab()
    build_retrieve_tab()
    stats_outputs = build_stats_tab()
    demo.load(load_stats, outputs=stats_outputs)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0", server_port=7860, share=False, auth=(ID, PASSWORD)
    )
