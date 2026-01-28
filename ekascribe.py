"""
Eka Scribe SDK - Implementation using REST API

Implements the EkaScribe v2 API flow based on official documentation:
https://developer.eka.care/api-reference/health-ai/ekascribe/ekascribe-v2/overview

API Flow:
1. POST /connect-auth/v1/account/login - Authentication
2. POST /v1/file-upload - Get presigned URL (with action=ekascribe-v2)
3. POST to S3 - Upload audio file using presigned URL fields
4. POST /voice/api/v2/transaction/init/{txn_id} - Initialize transcription
5. GET /voice/api/v3/status/{txn_id} - Poll for results
"""

import httpx
import os
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import time


@dataclass
class TranscriptionConfig:
    """Configuration for the transcription process."""
    mode: str = "consultation"
    model_type: str = "pro"
    input_languages: List[str] = None
    output_language: str = "en-IN"
    speciality: str = "general_medicine"
    templates: List[Dict[str, Any]] = None

    def __post_init__(self):
        if self.input_languages is None:
            self.input_languages = ["hi", "en-IN"]
        if self.templates is None:
            self.templates = [{
                "template_id": "eka_emr_template",
                "codification_needed": True
            }]


class EkaScribeClient:
    """
    Client for EkaScribe API v2.
    Implements the official SDK interface using REST API calls.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        base_url: str = "https://api.eka.care"
    ):
        self.client_id = client_id
        self.client_secret = client_secret
        self.base_url = base_url
        self._access_token: Optional[str] = None
        self._http_client = httpx.Client(timeout=120.0)

    def _get_token(self) -> str:
        """Authenticate and get access token."""
        if self._access_token:
            return self._access_token

        response = self._http_client.post(
            f"{self.base_url}/connect-auth/v1/account/login",
            json={
                "client_id": self.client_id,
                "client_secret": self.client_secret
            }
        )
        response.raise_for_status()
        data = response.json()
        self._access_token = data.get("access_token")
        if not self._access_token:
            raise RuntimeError("Authentication failed: no access token received")
        return self._access_token

    def _auth_headers(self) -> Dict[str, str]:
        """Get headers with authorization token."""
        token = self._get_token()
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }

    def get_presigned_url(self, txn_id: str) -> Dict[str, Any]:
        """
        Get a presigned URL for uploading audio files.
        Uses the /v1/file-upload endpoint with action=ekascribe-v2
        """
        response = self._http_client.post(
            f"{self.base_url}/v1/file-upload",
            headers=self._auth_headers(),
            params={
                "txn_id": txn_id,
                "action": "ekascribe-v2"
            }
        )
        response.raise_for_status()
        return response.json()

    def upload_audio(
        self,
        upload_data: Dict[str, Any],
        folder_path: str,
        audio_file_path: str
    ) -> Dict[str, Any]:
        """
        Upload audio file to S3 using presigned URL.
        
        Args:
            upload_data: The uploadData object from get_presigned_url response
            folder_path: The folderPath from get_presigned_url response
            audio_file_path: Local path to the audio file
            
        Returns:
            dict with key and size of uploaded file
        """
        file_path = Path(audio_file_path)
        file_name = file_path.name
        
        # Copy fields and set the key
        fields = upload_data['fields'].copy()
        fields['key'] = folder_path + file_name
        
        # Read file content into memory to avoid Windows file handle issues with httpx
        # Explicitly convert to str and print path for debugging
        file_path_str = str(file_path)
        print(f"DEBUG: Attempting to open file: '{file_path_str}', Exists: {os.path.exists(file_path_str)}")
        
        try:
            with open(file_path_str, 'rb') as f:
                file_content = f.read()
        except OSError as e:
            print(f"DEBUG: FAILED to open file. Error: {e}")
            raise
            
        files = {'file': (file_name, file_content)}
        
        print(f"DEBUG: Uploading file: {file_name} ({len(file_content)} bytes)")
        
        try:
            response = self._http_client.post(
                upload_data['url'],
                data=fields,
                files=files,
                timeout=300.0  # Allow longer timeout for file upload
            )
        except Exception as e:
            print(f"DEBUG: HTTPX upload failed. Error: {e}")
            raise
        
        if response.status_code == 204:
            return {
                'key': folder_path + file_name,
                'size': os.path.getsize(audio_file_path)
            }
        else:
            raise RuntimeError(f"Upload failed with status {response.status_code}: {response.text}")

    def initialize_transcription(
        self,
        txn_id: str,
        config: TranscriptionConfig,
        audio_files: List[str],
        s3_folder_url: str
    ) -> Dict[str, Any]:
        """
        Initialize the transcription process.
        
        Args:
            txn_id: Transaction ID
            config: TranscriptionConfig with settings
            audio_files: List of audio file names (just names, not full paths)
            s3_folder_url: The S3 URL + folder path for the uploaded files
        """
        payload = {
            "mode": config.mode,
            "transfer": "non-vaded",
            "batch_s3_url": s3_folder_url,
            "client_generated_files": audio_files,
            "model_type": config.model_type,
            "input_language": config.input_languages if isinstance(config.input_languages, list) else [config.input_languages],
            "output_language": config.output_language,
            "speciality": config.speciality,
            "output_format_template": config.templates
        }

        print(f"DEBUG: init transaction payload: {payload}")

        response = self._http_client.post(
            f"{self.base_url}/voice/api/v2/transaction/init/{txn_id}",
            headers=self._auth_headers(),
            json=payload
        )
        
        if response.status_code != 200:
            print(f"DEBUG: init transaction FAILED with status {response.status_code}")
            print(f"DEBUG: Response body: {response.text}")
            
        response.raise_for_status()
        return response.json()

    def poll_results(
        self,
        txn_id: str,
        max_attempts: int = 60,
        interval: int = 5
    ) -> Dict[str, Any]:
        """
        Poll for transcription results.
        
        Status codes:
        - 200: Success, all done
        - 202: Still processing
        - 206: Partial content (some templates succeeded)
        """
        for attempt in range(max_attempts):
            response = self._http_client.get(
                f"{self.base_url}/voice/api/v3/status/{txn_id}",
                headers=self._auth_headers()
            )

            if response.status_code == 200:
                return response.json()
            elif response.status_code == 206:
                # Partial content - some succeeded
                return response.json()
            elif response.status_code == 202:
                # Still processing
                time.sleep(interval)
                continue
            else:
                response.raise_for_status()

        raise TimeoutError(f"Transcription did not complete within {max_attempts * interval} seconds")

    def close(self):
        """Close the HTTP client."""
        self._http_client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
