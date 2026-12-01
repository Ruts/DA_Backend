import io
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from farmer_service import AdviceUnavailableError, FarmerService, iso, utcnow
from mobile_api import create_mobile_router
from station_service import StationService
from test_farmer_service import Container


class MobileTests(unittest.TestCase):
    def setUp(self):
        self.users, self.farms, self.chats, self.jobs, self.interactions = (Container() for _ in range(5))
        self.messenger = Mock()
        self.adviser = Mock(return_value="Ask a local agronomist to inspect the crop.")
        self.service = FarmerService(
            self.users, self.farms, self.chats, self.jobs, self.messenger, self.adviser, self.interactions,
        )
        self.service.access = StationService(self.service)
        self.user = self.users.create_item({
            "id": "254700000001", "phoneNumber": "254700000001", "name": "Test farmer",
            "language": "en", "active": True, "onboardingStep": "ready",
        })
        self.farm = self.farms.create_item({
            "id": "farm1", "owner": self.user["phoneNumber"], "name": "North", "crop": "Maize",
            "acreage": 2, "latitude": -1, "longitude": 36,
        })
        self.actor = {"phone": self.user["phoneNumber"]}
        self.blobs = Mock()
        app = FastAPI()
        app.include_router(create_mobile_router(self.service, self.blobs, lambda: self.actor))
        self.client = TestClient(app)
        self.request_id = str(uuid4())

    def send(self, **fields):
        files = fields.pop("files", None)
        return self.client.post("/mobile/messages", data={
            "requestId": self.request_id, "farmId": "farm1", "message": "Why are leaves yellow?", **fields,
        }, files=files)

    def test_direct_advice_is_farm_scoped_saved_and_idempotent_without_whatsapp(self):
        self.farms.create_item({**self.farm, "id": "farm2"})
        self.chats.create_item({
            "id": "unrelated", "user": self.user["phoneNumber"], "farmId": "farm2",
            "role": "user", "message": "Not this farm", "timestamp": iso(utcnow()),
        })
        first = self.send()
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(self.send().json(), first.json())
        self.adviser.assert_called_once()
        self.assertEqual(self.adviser.call_args.args[1]["id"], "farm1")
        self.assertTrue(all(item["farmId"] == "farm1" for item in self.adviser.call_args.args[2]))
        self.assertEqual(len(self.interactions.items), 2)
        self.assertTrue(all(item["channel"] == "mobile" for item in self.interactions.items.values()))
        self.messenger.text.assert_not_called()
        self.assertEqual(self.send(message="Different question").status_code, 409)

    def test_photo_validated_stored_privately_and_returned_only_to_authorised_user(self):
        photo = io.BytesIO()
        Image.new("RGB", (4, 4), "green").save(photo, format="PNG")
        data = photo.getvalue()
        result = self.send(files={"photo": ("crop.png", data, "image/png")})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(self.adviser.call_args.args[-1], (data, "image/png"))
        chat = next(item for item in self.chats.items.values() if item["role"] == "user")
        self.blobs.download_blob.return_value.readall.return_value = data
        response = self.client.get("/mobile/photos/" + chat["id"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, data)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.actor["phone"] = "254700000002"
        self.users.create_item({"id": "254700000002", "phoneNumber": "254700000002", "active": True})
        self.assertEqual(self.client.get("/mobile/photos/" + chat["id"]).status_code, 403)

    def test_invalid_images_and_empty_messages_do_not_call_ai(self):
        self.assertEqual(self.send(message="").status_code, 422)
        self.assertEqual(self.send(files={"photo": ("crop.png", b"not a photo", "image/png")}).status_code, 422)
        self.assertEqual(self.send(files={"photo": ("huge.png", b"x" * (5 * 1024 * 1024 + 1), "image/png")}).status_code, 413)
        self.adviser.assert_not_called()
        self.blobs.upload_blob.assert_not_called()

    def test_wrong_owner_archived_farm_and_disabled_service_are_rejected(self):
        self.assertEqual(self.send(farmId="missing").status_code, 404)
        self.farm["active"] = False
        self.farms.upsert_item(self.farm)
        self.assertEqual(self.send().status_code, 404)
        self.farm["active"] = True
        self.farms.upsert_item(self.farm)
        self.users.create_item({
            "id": "farmer-service-config", "recordType": "serviceConfig",
            "rules": {"chat": {"enabled": False, "scope": "all", "stationIds": []}},
        })
        self.assertEqual(self.send().status_code, 403)
        self.adviser.assert_not_called()

    def test_ai_failure_is_explicit_and_saved_question_does_not_duplicate_on_retry(self):
        self.adviser.side_effect = AdviceUnavailableError("Provider unavailable")
        with self.assertLogs("mobile_api", level="WARNING"):
            result = self.send()
        self.assertEqual(result.status_code, 503)
        self.assertEqual(self.send().status_code, 409)
        self.assertEqual(len(self.chats.items), 1)
        self.messenger.text.assert_not_called()

    def test_takeover_pauses_ai_and_staff_can_reply_directly_outside_whatsapp_window(self):
        self.user["handoff"] = {"paused": True, "revision": "takeover"}
        self.service.save_user(self.user)
        result = self.send()
        self.assertEqual(result.json()["status"], "awaiting_staff")
        self.adviser.assert_not_called()
        self.actor.update(accountId="staff1", role="admin", phone="admin@example.invalid")
        reply = {"requestId": str(uuid4()), "farmId": "farm1", "message": "An agronomist will help.", "revision": "takeover"}
        url = "/mobile/staff/conversations/254700000001/messages"
        first = self.client.post(url, json=reply)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(self.client.post(url, json=reply).json(), first.json())
        self.messenger.text.assert_not_called()
        self.assertEqual(next(i for i in self.chats.items.values() if i["role"] == "assistant")["senderType"], "staff")
        self.assertEqual(self.send().status_code, 403)

    def test_station_staff_cannot_read_or_reply_to_another_station(self):
        self.actor.update(accountId="staff1", role="staff", phone="staff@example.invalid", stationId="station-other")
        self.users.create_item({
            "id": "station-other", "recordType": "station", "active": True, "name": "Other",
            "latitude": 10, "longitude": 10, "radiusKm": 1,
        })
        response = self.client.post("/mobile/staff/conversations/254700000001/messages", json={
            "requestId": str(uuid4()), "farmId": "farm1", "message": "Private reply", "revision": "",
        })
        self.assertEqual(response.status_code, 403)

    def test_in_app_inbound_never_opens_whatsapp_reply_window(self):
        self.send()
        self.assertFalse(self.service.conversation(self.user)["windowOpen"])

    def test_takeover_during_generation_discards_ai_answer(self):
        def takeover(*args):
            user = self.service.find_user(self.user["phoneNumber"])
            user["handoff"] = {"paused": True, "revision": "new"}
            self.service.save_user(user)
            return "Not sent"
        self.adviser.side_effect = takeover
        response = self.send()
        self.assertEqual(response.json()["status"], "awaiting_staff")
        self.assertFalse(any(item["role"] == "assistant" for item in self.chats.items.values()))


if __name__ == "__main__":
    unittest.main()
