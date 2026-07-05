from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from botocore.exceptions import ClientError
from pydantic import BaseModel
from dotenv import load_dotenv

import boto3
import logging
import os
import shutil
import time
import uuid


# ----------------------------------------------------
# Load Environment Variables
# ----------------------------------------------------

load_dotenv(override=True)

AWS_REGION = os.getenv("AWS_REGION")
KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID")
MODEL_ARN = os.getenv("MODEL_ARN")
S3_BUCKET = os.getenv("S3_BUCKET")
DATA_SOURCE_ID = os.getenv("DATA_SOURCE_ID")


# ----------------------------------------------------
# Logging
# ----------------------------------------------------

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename="logs/app.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

logger = logging.getLogger(__name__)
logger.info("Using AWS region: %s", AWS_REGION)
logger.info("Using model ARN/profile: %s", MODEL_ARN)


# ----------------------------------------------------
# AWS Clients
# ----------------------------------------------------

bedrock_runtime = boto3.client(
    "bedrock-agent-runtime",
    region_name=AWS_REGION,
)

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION,
)

bedrock_agent = boto3.client(
    "bedrock-agent",
    region_name=AWS_REGION,
)


# ----------------------------------------------------
# FastAPI
# ----------------------------------------------------

app = FastAPI(
    title="AWS Bedrock RAG API",
    version="1.0",
)


# ----------------------------------------------------
# CORS
# ----------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------
# Request Models
# ----------------------------------------------------

class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


# ----------------------------------------------------
# Root
# ----------------------------------------------------

@app.get("/")
def root():
    return {
        "message": "AWS Bedrock RAG API Running",
    }


# ----------------------------------------------------
# Health
# ----------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
    }


# ----------------------------------------------------
# Ask Bedrock
# ----------------------------------------------------

def ask_bedrock(question: str, session_id: str | None = None):
    if not KNOWLEDGE_BASE_ID:
        raise ValueError("KNOWLEDGE_BASE_ID is not configured")

    if not MODEL_ARN:
        raise ValueError("MODEL_ARN is not configured")

    config = {
        "type": "KNOWLEDGE_BASE",
        "knowledgeBaseConfiguration": {
            "knowledgeBaseId": KNOWLEDGE_BASE_ID,
            "modelArn": MODEL_ARN,
            "retrievalConfiguration": {
                "vectorSearchConfiguration": {
                    "numberOfResults": 8,
                },
            },
            "generationConfiguration": {
                "promptTemplate": {
                    "textPromptTemplate": """
You are an AI document assistant.

Instructions:

- Answer ONLY using the retrieved documents.
- Never make up information.
- If the answer is unavailable say:
"I couldn't find this information in the uploaded documents."
- Answer in the same language as the user's question.
- Be concise.
- If possible mention the document name.

$search_results$

Question:

$query$
""",
                },
                "inferenceConfig": {
                    "textInferenceConfig": {
                        "temperature": 0,
                        "maxTokens": 1024,
                        "topP": 0.9,
                    },
                },
            },
        },
    }

    kwargs = {
        "input": {
            "text": question,
        },
        "retrieveAndGenerateConfiguration": config,
    }

    if session_id:
        kwargs["sessionId"] = session_id

    return bedrock_runtime.retrieve_and_generate(**kwargs)


# ----------------------------------------------------
# Upload and Ingestion Helpers
# ----------------------------------------------------

def upload_to_s3(local_file: str, filename: str):
    if not S3_BUCKET:
        raise ValueError("S3_BUCKET is not configured")

    s3.upload_file(
        local_file,
        S3_BUCKET,
        filename,
    )

    return f"s3://{S3_BUCKET}/{filename}"


def start_ingestion():
    if not KNOWLEDGE_BASE_ID:
        raise ValueError("KNOWLEDGE_BASE_ID is not configured")

    if not DATA_SOURCE_ID:
        raise ValueError("DATA_SOURCE_ID is not configured")

    return bedrock_agent.start_ingestion_job(
        knowledgeBaseId=KNOWLEDGE_BASE_ID,
        dataSourceId=DATA_SOURCE_ID,
        description="Uploaded via FastAPI",
    )


def get_ingestion_job(job_id: str):
    if not KNOWLEDGE_BASE_ID:
        raise ValueError("KNOWLEDGE_BASE_ID is not configured")

    if not DATA_SOURCE_ID:
        raise ValueError("DATA_SOURCE_ID is not configured")

    return bedrock_agent.get_ingestion_job(
        knowledgeBaseId=KNOWLEDGE_BASE_ID,
        dataSourceId=DATA_SOURCE_ID,
        ingestionJobId=job_id,
    )


def parse_citations(response: dict):
    parsed_citations = []

    for citation in response.get("citations", []):
        try:
            refs = citation.get("retrievedReferences", [])

            for ref in refs:
                parsed_citations.append({
                    "document": ref.get("location", {}),
                    "text": ref.get("content", {}).get("text", ""),
                })

        except Exception:
            logger.exception("Failed to parse citation")

    return parsed_citations


# ----------------------------------------------------
# Chat Endpoint
# ----------------------------------------------------

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        logger.info("Question: %s", request.question)

        response = ask_bedrock(
            request.question,
            request.session_id,
        )

        answer = response["output"]["text"]
        session_id = response.get("sessionId")
        parsed_citations = parse_citations(response)

        return {
            "success": True,
            "question": request.question,
            "answer": answer,
            "sessionId": session_id,
            "citations": parsed_citations,
            "timestamp": time.time(),
        }

    except ClientError as exc:
        logger.exception(exc)
        message = exc.response.get("Error", {}).get("Message", str(exc))

        return {
            "success": False,
            "aws_error": message,
        }

    except Exception as exc:
        logger.exception(exc)

        return {
            "success": False,
            "error": str(exc),
        }


# ----------------------------------------------------
# Upload Endpoint
# ----------------------------------------------------

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    local_path = None

    try:
        if file.size is not None and file.size > 25 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Maximum upload size is 25MB",
            )

        extension = file.filename.rsplit(".", 1)[-1].lower()
        allowed = {
            "pdf",
            "docx",
            "txt",
            "html",
            "md",
        }

        if extension not in allowed:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type",
            )

        os.makedirs("uploads", exist_ok=True)

        filename = f"{uuid.uuid4()}_{file.filename}"
        local_path = os.path.join("uploads", filename)

        with open(local_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        if os.path.getsize(local_path) > 25 * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail="Maximum upload size is 25MB",
            )

        upload_to_s3(
            local_path,
            filename,
        )

        ingestion = start_ingestion()

        return {
            "success": True,
            "filename": filename,
            "message": "Uploaded successfully",
            "ingestionJob": ingestion["ingestionJob"]["ingestionJobId"],
            "timestamp": time.time(),
        }

    except HTTPException:
        raise

    except ClientError as exc:
        logger.exception(exc)
        message = exc.response.get("Error", {}).get("Message", str(exc))

        return {
            "success": False,
            "aws_error": message,
        }

    except Exception as exc:
        logger.exception(exc)

        return {
            "success": False,
            "error": str(exc),
        }

    finally:
        if local_path and os.path.exists(local_path):
            os.remove(local_path)


# ----------------------------------------------------
# Documents Endpoint
# ----------------------------------------------------

@app.get("/documents")
def documents():
    try:
        if not S3_BUCKET:
            raise ValueError("S3_BUCKET is not configured")

        objects = s3.list_objects_v2(
            Bucket=S3_BUCKET,
        )

        files = []

        if "Contents" in objects:
            for obj in objects["Contents"]:
                files.append({
                    "filename": obj["Key"],
                    "size_mb": round(obj["Size"] / 1024 / 1024, 2),
                    "last_modified": obj["LastModified"],
                })

        return {
            "success": True,
            "count": len(files),
            "documents": files,
        }

    except ClientError as exc:
        logger.exception(exc)
        message = exc.response.get("Error", {}).get("Message", str(exc))

        return {
            "success": False,
            "aws_error": message,
        }

    except Exception as exc:
        logger.exception(exc)

        return {
            "success": False,
            "error": str(exc),
        }


# ----------------------------------------------------
# Delete Document Endpoint
# ----------------------------------------------------

@app.delete("/documents/{filename}")
def delete_document(filename: str):
    try:
        if not S3_BUCKET:
            raise ValueError("S3_BUCKET is not configured")

        s3.delete_object(
            Bucket=S3_BUCKET,
            Key=filename,
        )

        ingestion = start_ingestion()

        return {
            "success": True,
            "deleted": filename,
            "ingestionJob": ingestion["ingestionJob"]["ingestionJobId"],
            "timestamp": time.time(),
        }

    except ClientError as exc:
        logger.exception(exc)
        message = exc.response.get("Error", {}).get("Message", str(exc))

        return {
            "success": False,
            "aws_error": message,
        }

    except Exception as exc:
        logger.exception(exc)

        return {
            "success": False,
            "error": str(exc),
        }


# ----------------------------------------------------
# Manual Sync Endpoint
# ----------------------------------------------------

@app.post("/sync")
def sync():
    try:
        job = start_ingestion()

        return {
            "success": True,
            "job": job,
            "timestamp": time.time(),
        }

    except ClientError as exc:
        logger.exception(exc)
        message = exc.response.get("Error", {}).get("Message", str(exc))

        return {
            "success": False,
            "aws_error": message,
        }

    except Exception as exc:
        logger.exception(exc)

        return {
            "success": False,
            "error": str(exc),
        }


# ----------------------------------------------------
# Ingestion Status Endpoint
# ----------------------------------------------------

@app.get("/ingestion/{job_id}")
def ingestion(job_id: str):
    try:
        return get_ingestion_job(job_id)

    except ClientError as exc:
        logger.exception(exc)
        message = exc.response.get("Error", {}).get("Message", str(exc))

        return {
            "success": False,
            "aws_error": message,
        }

    except Exception as exc:
        logger.exception(exc)

        return {
            "success": False,
            "error": str(exc),
        }
