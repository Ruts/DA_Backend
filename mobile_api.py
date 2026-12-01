import hashlib
import io
import logging
from uuid import UUID

from azure.core import MatchConditions
from azure.cosmos.exceptions import CosmosResourceExistsError
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from farmer_service import AdviceUnavailableError, automation_paused, automation_revision, iso, utcnow
from meta_whatsapp import phone_aliases, phone_id

logger = logging.getLogger(__name__)
MAX_IMAGE_BYTES = 5 * 1024 * 1024
IMAGE_TYPES = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


class StaffReply(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    requestId: UUID
    farmId: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=4000)
    revision: str = Field(max_length=200)


def create_mobile_router(service, images, current_user):
    router = APIRouter(prefix="/mobile")

    def farmer(actor=Depends(current_user)):
        if actor.get("accountId"):
            raise HTTPException(403, "Farmer sign-in required.")
        return actor

    def reserve(owner, request_id, fingerprint):
        record = {
            "id": "mobile-" + hashlib.sha256(f"{owner}:{request_id}".encode()).hexdigest(),
            "owner": owner, "kind": "mobile",
            "status": "processing", "fingerprint": fingerprint, "createdAt": iso(utcnow()),
        }
        try:
            return service.jobs.create_item(record), False
        except CosmosResourceExistsError:
            records = list(service.jobs.query_items(
                "SELECT * FROM c WHERE c.id = @id",
                parameters=[{"name": "@id", "value": record["id"]}], partition_key=owner,
            ))
            if not records or records[0]["fingerprint"] != fingerprint:
                raise HTTPException(409, "This request ID belongs to a different message.")
            previous = records[0]
            if previous["status"] == "completed":
                return previous, True
            raise HTTPException(409, "This request was already submitted. Refresh history before sending again.")

    def save_job(job):
        return service.jobs.replace_item(
            item=job["id"], body=job, etag=job["_etag"], match_condition=MatchConditions.IfNotModified,
        )

    def store(owner, farm_id, role, content, source, image_blob=None, staff=None):
        record = {
            "id": source + "-" + role, "user": owner, "farmId": farm_id, "role": role,
            "message": content, "timestamp": iso(utcnow()), "channel": "mobile",
        }
        if image_blob:
            record["imageBlob"] = image_blob
        if staff:
            record.update(senderType="staff", staffPhone=staff)
        service.save_portal_chat(record)
        return record

    @router.post("/messages")
    def advice(
        requestId: UUID = Form(...), farmId: str = Form(..., min_length=1, max_length=200),
        message: str = Form(default="", max_length=4000),
        photo: UploadFile | None = File(default=None), actor=Depends(farmer),
    ):
        user = service.authorised_user(actor, actor["phone"])
        if user.get("onboardingStep") != "ready":
            raise HTTPException(409, "Finish registration on WhatsApp before using in-app advice.")
        service.access.require_feature(actor, "chat", farmId)
        farm = service.farm(user, farmId)
        if not message.strip() and not photo:
            raise HTTPException(422, "Enter a question or attach a crop photo.")
        image, data = None, b""
        if photo:
            data = photo.file.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "Crop photos must be at most 5 MB.")
            try:
                with Image.open(io.BytesIO(data)) as decoded:
                    mime = IMAGE_TYPES.get(decoded.format)
                    if not mime or decoded.width * decoded.height > 25_000_000:
                        raise HTTPException(422, "Use a JPEG, PNG or WebP photo under 25 megapixels.")
                    decoded.verify()
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
                raise HTTPException(422, "The uploaded file is not a valid crop photo.") from error
            image = (data, mime)
        owner = phone_id(user["phoneNumber"])
        question = message.strip() or "Describe this crop photo and explain what further information is needed."
        fingerprint = hashlib.sha256(f"{farmId}:{question}:".encode() + data).hexdigest()
        job, repeated = reserve(owner, requestId, fingerprint)
        if repeated:
            return job["result"]
        try:
            image_blob = None
            if image:
                image_blob = job["id"]
                images.upload_blob(name=image_blob, data=data, overwrite=True)
            inbound = store(owner, farmId, "user", question, job["id"], image_blob)
            latest = service.find_user(owner)
            if automation_paused(latest):
                result = {"status": "awaiting_staff", "messageId": inbound["id"], "reply": None}
            else:
                history = list(service.chats.query_items(
                    "SELECT TOP 10 * FROM c WHERE ARRAY_CONTAINS(@phones, c.user) "
                    "AND c.farmId = @farm ORDER BY c.timestamp DESC",
                    parameters=[{"name": "@phones", "value": phone_aliases(owner)},
                                {"name": "@farm", "value": farmId}], enable_cross_partition_query=True,
                ))
                answer = service.adviser(user, farm, list(reversed(history)), question, image)
                latest = service.find_user(owner)
                if not latest or latest.get("active") is False:
                    raise HTTPException(403, "Farmer account is unavailable.")
                service.access.require_feature(actor, "chat", farmId)
                service.farm(latest, farmId)
                if automation_paused(latest) or automation_revision(latest) != automation_revision(user):
                    result = {"status": "awaiting_staff", "messageId": inbound["id"], "reply": None}
                else:
                    reply = store(owner, farmId, "assistant", answer, job["id"])
                    result = {"status": "completed", "messageId": inbound["id"], "reply": reply["message"]}
            job.update(status="completed", result=result, completedAt=iso(utcnow()))
            save_job(job)
            return result
        except AdviceUnavailableError as error:
            job.update(status="failed", lastErrorType=type(error.__cause__ or error).__name__)
            save_job(job)
            logger.warning("Mobile advice unavailable for request %s.", job["id"])
            raise HTTPException(503, "Advice is temporarily unavailable. Your question is saved; try again later.") from error
        except Exception as error:
            job.update(status="failed", lastErrorType=type(error).__name__)
            save_job(job)
            logger.exception("Mobile request %s failed.", job["id"])
            raise

    @router.post("/staff/conversations/{phone}/messages")
    def reply(phone: str, values: StaffReply, actor=Depends(current_user)):
        if not service.staff(actor):
            raise HTTPException(403, "Staff access required.")
        user = service.authorised_user(actor, phone)
        service.farm(user, values.farmId)
        if not automation_paused(user) or automation_revision(user) != values.revision:
            raise HTTPException(409, "Take over the conversation and refresh before replying.")
        owner = phone_id(user["phoneNumber"])
        fingerprint = hashlib.sha256(
            f"staff:{actor['phone']}:{values.farmId}:{values.message}:{values.revision}".encode()
        ).hexdigest()
        job, repeated = reserve(owner, values.requestId, fingerprint)
        if repeated:
            return job["result"]
        latest = service.authorised_user(actor, phone)
        if not automation_paused(latest) or automation_revision(latest) != values.revision:
            job.update(status="cancelled")
            save_job(job)
            raise HTTPException(409, "Conversation controls changed before the reply was stored.")
        record = store(owner, values.farmId, "assistant", values.message, job["id"], staff=actor["phone"])
        result = {"status": "stored", "id": record["id"]}
        job.update(status="completed", result=result, completedAt=iso(utcnow()))
        save_job(job)
        return result

    @router.get("/photos/{chat_id}")
    def photo(chat_id: str, actor=Depends(current_user)):
        records = list(service.chats.query_items(
            "SELECT * FROM c WHERE c.id = @id",
            parameters=[{"name": "@id", "value": chat_id}], enable_cross_partition_query=True,
        ))
        if not records or not records[0].get("imageBlob"):
            raise HTTPException(404, "Photo not found.")
        record = records[0]
        service.authorised_user(actor, record["user"], include_inactive=True)
        if not actor.get("accountId"):
            service.access.require_feature(actor, "chat", record["farmId"])
        data = images.download_blob(record["imageBlob"]).readall()
        with Image.open(io.BytesIO(data)) as decoded:
            mime = IMAGE_TYPES[decoded.format]
        return Response(data, media_type=mime, headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    return router
