from backend.celery_app import celery_app
from backend.chunker import ChunkingError
from backend.filestore.base_filestore import FileStoreError
from backend.ingestors.base_ingestor import BaseIngestor, IngestionError
from backend.config import CHUNKER, FILE_STORE, VECTOR_STORE, APP_STATE, ENCODER
from backend.app_state import AppStateError
from backend.text_encoders import EmbeddingError
from backend.vector_store.base_vector_store import VectorStoreError


@celery_app.task(name="tasks.ingest_file")
def process_ingest_file(file_id, app_state_id, use_api=False) -> str:
    """Ingest the stored file end to end and return the file id."""

    try:
        file = FILE_STORE.get(file_id)
        print(f"Starting processing for {file.file_name}...")

        ingestor: BaseIngestor | None = BaseIngestor.ingestor_map.get(
            file.extension, None
        )

        if ingestor is None:
            raise IngestionError(f"No ingestor found for file type: {file.extension}")

        text, metadata = ingestor.extract_text(file, use_api=use_api)
        if not text or not text.strip():
            raise IngestionError(f"No text could be extracted from {file.file_name} ")
        APP_STATE.update_file(app_state_id, "Ingestion Complete")
        print(f"Ingestion complete for {file.file_name}...")
        text_chunks = CHUNKER.split_text(text)
        APP_STATE.update_file(app_state_id, "Chunking Complete")
        print(f"Chunking complete for {file.file_name}...")
        text_embeddings = ENCODER.encode_documents(text_chunks)
        print(f"Embedding complete for {file.file_name}...")
        VECTOR_STORE.add(text_chunks, text_embeddings, [metadata] * len(text_chunks))
        APP_STATE.update_file(app_state_id, "Embedding Complete")
        print(f"Vector embeddings complete for {file.file_name}...")
        APP_STATE.update_file(app_state_id, "Ingestion Successful")

        print(f"Finished processing {file.file_name}!")

    except IngestionError as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"Ingestion Error: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"

        return f"Ingestion Error: {e}"

    except AppStateError as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"AppState Error: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"
        return f"AppState Error: {e}"

    except ChunkingError as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"Chunking Error: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"
        return f"Chunking Error: {e}"

    except EmbeddingError as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"Embedding Error: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"
        return f"Embedding Error: {e}"

    except VectorStoreError as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"VectorStore Error: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"
        return f"VectorStore Error: {e}"

    except FileStoreError as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"Ingestion Error: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"
        return f"Ingestion Error: {e}"
    except Exception as e:
        try:
            APP_STATE.update_file(
                app_state_id,
                status="Ingestion Failed",
                error_msg=f"Unexpected error during ingestion: {e}",
            )
        except AppStateError as app_state_e:
            return f"AppState Error: {app_state_e}"
        return f"Unexpected error: {e}"
