import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import trimesh
from fastapi.testclient import TestClient
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.IFSelect import IFSelect_ReturnStatus
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

from contracts import WorkflowError, read_json, save_json
from main import app
from orca import find_orca, write_plate


class ManualWorkflowTest(unittest.TestCase):
    def setUp(self):
        try:
            executable = find_orca()
        except WorkflowError:
            self.skipTest("OrcaSlicer is required for the integration test")
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.jobs = self.folder / "jobs"
        self.enterContext(patch("main.JOBS", self.jobs))
        self.enterContext(patch("agent.JOBS", self.jobs))
        self.enterContext(patch("contracts.JOBS", self.jobs))
        self.enterContext(patch("contracts.PROFILES", Path(__file__).resolve().parents[2] / "profiles"))
        self.enterContext(patch.dict(os.environ, {"ORCA_SLICER_BIN": str(executable), "LLM_MODE": "local"}))
        self.client = self.enterContext(TestClient(app))

    def create(self, files, prompt, profile_id="creality-ender-3-v3-se-pla"):
        response = self.client.post("/api/jobs", files=files, data={
            "profile_id": profile_id, "prompt": prompt,
        })
        self.assertEqual(response.status_code, 202, response.text)
        return f"/api/jobs/{response.json()['job_id']}"

    def state(self, endpoint, expected):
        state = self.client.get(endpoint).json()
        self.assertEqual(state["status"], expected, state.get("error"))
        return state

    def test_mixed_models_and_revision_guard_on_manual_placement(self):
        mesh = trimesh.creation.box(extents=[18, 12, 6])
        container = self.folder / "box.3mf"
        write_plate(container, [trimesh.creation.box(extents=[16, 11, 5])])
        step = self.folder / "box.step"
        writer = STEPControl_Writer()
        self.assertEqual(writer.Transfer(BRepPrimAPI_MakeBox(7, 9, 3).Shape(), STEPControl_AsIs),
                         IFSelect_ReturnStatus.IFSelect_RetDone)
        self.assertEqual(writer.Write(str(step)), IFSelect_ReturnStatus.IFSelect_RetDone)
        for path in (container, step):
            preview = self.client.post("/api/model-preview", files={"model": (path.name, path.read_bytes())})
            self.assertEqual(preview.status_code, 200, preview.text[:1000])
        broken = self.client.post("/api/model-preview", files={"model": ("broken.3mf", b"broken")})
        self.assertEqual(broken.json()["detail"]["code"], "INVALID_3MF")

        endpoint = self.create([
            ("model", ("primary.stl", mesh.export(file_type="stl"))),
            ("model", (container.name, container.read_bytes())),
            ("model", (step.name, step.read_bytes())),
        ], "Печатай вместе, без поддержек")
        plan = self.state(endpoint, "review")["result"]
        original = plan["project"]["orientation"]["parts"]
        self.assertEqual([item["name"] for item in original], ["primary.stl", "box.3mf", "box.step"])
        self.assertEqual(self.client.get(endpoint + "/toolpaths/1/1").status_code, 409)
        self.assertEqual(self.client.post(endpoint + "/approve", json={"revision": 1}).status_code, 202)
        self.state(endpoint, "approved")
        self.assertEqual(self.client.get(endpoint + "/toolpaths/1/1").status_code, 200)

        left, bottom, right, top = original[1]["bounds_xy_mm"]
        for x, y, error in (
            ((left + right) / 2, (bottom + top) / 2, "PLACEMENT_COLLISION"),
            (-10, -10, "PLACEMENT_OUTSIDE_BED"),
        ):
            rejected = self.client.post(endpoint + "/placement", json={
                "revision": 1, "instance_id": "0-0", "x_mm": x, "y_mm": y, "rotation_deg": 37,
            })
            self.assertEqual(rejected.status_code, 422, rejected.text)
            self.assertEqual(rejected.json()["detail"]["code"], error)
            self.assertEqual(self.state(endpoint, "approved")["revision"], 1)

        change = {"revision": 1, "instance_id": "0-0", "x_mm": 170, "y_mm": 165, "rotation_deg": 37}
        response = self.client.post(endpoint + "/placement", json=change)
        self.assertEqual(response.status_code, 200, response.text)
        state = self.state(endpoint, "review")
        self.assertEqual(state["revision"], 2)
        parts = state["result"]["project"]["orientation"]["parts"]
        moved = parts[0]
        self.assertEqual(parts[1:], original[1:])
        self.assertEqual(state["result"]["project"]["variant"], plan["project"]["variant"])
        self.assertAlmostEqual((moved["yaw_deg"] - original[0]["yaw_deg"]) % 360, 37)
        low_x, low_y, high_x, high_y = moved["bounds_xy_mm"]
        np.testing.assert_allclose([(low_x + high_x) / 2, (low_y + high_y) / 2], [170, 165], atol=1e-5)
        self.assertEqual(self.client.post(endpoint + "/placement", json=change).status_code, 409)
        self.assertEqual(self.client.post(endpoint + "/approve", json={"revision": 1}).status_code, 409)
        self.assertEqual(self.client.get(endpoint + "/toolpaths/1/1").status_code, 409)

        response = self.client.post(endpoint + "/revise", json={"revision": 2, "prompt": "Печатай без поддержек"})
        self.assertEqual(response.status_code, 202, response.text)
        state = self.state(endpoint, "review")
        fixed = next(item for item in state["result"]["project"]["orientation"]["parts"] if item["instance_id"] == "0-0")
        self.assertTrue(fixed["manual_position"])
        np.testing.assert_allclose(fixed["model_to_plate"], moved["model_to_plate"], atol=1e-5)

        self.assertEqual(self.client.post(endpoint + "/approve", json={"revision": 3}).status_code, 202)
        self.state(endpoint, "approved")
        url = endpoint + "/toolpaths/3/1"
        index = self.client.get(url).json()["layers"]
        self.assertGreater(len(index), 1)
        self.assertLess(index[0], index[-1])
        layer = self.client.get(url + "?layer=1").json()
        points = np.reshape(layer["extrusion"], (-1, 2))
        self.assertTrue(np.any(np.linalg.norm(points - [170, 165], axis=1) < 12))
        self.assertEqual(self.client.get(url + "?layer=0").status_code, 404)

    def test_original_benchy_is_analyzed_and_sliced(self):
        boat = Path(__file__).with_name("3DBenchy.stl")
        prompt = "попрочнее"
        endpoint = self.create({"model": (boat.name, boat.read_bytes())}, prompt, "anycubic-kobra-2-neo-pla")
        state = self.state(endpoint, "review")
        self.assertEqual(state["result"]["geometry"]["wall_faces_probed"], 225_154)
        self.assertEqual(self.client.get(endpoint + "/preview/1.stl").status_code, 200)
        with patch("nesting.project", side_effect=AssertionError("An empty table does not require full outline search")):
            response = self.client.post(endpoint + "/placement", json={"revision": 1, "instance_id": "0-0", "plate_id": 2})
        self.assertEqual(response.status_code, 200, response.text)
        moved = self.state(endpoint, "review")
        self.assertEqual(moved["prompt"], prompt)
        self.assertIn("новый стол № 2", moved["activity"])
        self.assertEqual(moved["history"][0]["content"], prompt)
        self.assertEqual(moved["result"]["project"]["variant"], state["result"]["project"]["variant"])
        self.assertEqual([plate["id"] for plate in moved["result"]["plates"]], [2])
        self.assertEqual(self.client.get(endpoint + "/preview/2.stl?plate=2").status_code, 200)
        self.assertEqual(self.client.post(endpoint + "/approve", json={"revision": 2}).status_code, 202)
        self.state(endpoint, "approved")
        archive = self.client.get(endpoint + "/artifacts/plate-2.gcode")
        self.assertEqual(archive.status_code, 200)
        index = self.client.get(endpoint + "/toolpaths/2/2")
        self.assertEqual(index.status_code, 200, index.text)
        self.assertGreater(len(index.json()["layers"]), 10)

    def test_empty_plate_persists_and_can_receive_models(self):
        cube = trimesh.creation.box(extents=[10, 10, 10]).export(file_type="stl")
        endpoint = self.create({"model": ("first.stl", cube)}, "Без поддержек")
        initial = self.state(endpoint, "review")["result"]
        second = {"revision": 1, "plate_id": 2}
        self.assertEqual(self.client.post(endpoint + "/plates", json=second).status_code, 200)
        state = self.state(endpoint, "review")
        self.assertEqual(state["result"], initial)
        self.assertEqual(state["reserved_plate_ids"], [2])
        self.assertEqual(self.client.post(endpoint + "/approve", json={"revision": 1}).status_code, 202)
        self.assertEqual(self.state(endpoint, "approved")["artifacts"], ["result.gcode.3mf", "result.gcode"])

        response = self.client.post(endpoint + "/models", data=second, files={"model": ("second.stl", cube)})
        self.assertEqual(response.status_code, 202, response.text)
        state = self.state(endpoint, "review")
        parts = state["result"]["project"]["orientation"]["parts"]
        self.assertEqual({part["name"]: part["plate_id"] for part in parts}, {"first.stl": 1, "second.stl": 2})
        self.assertEqual(parts[0]["model_to_plate"], initial["project"]["orientation"]["model_to_plate"])
        third = {"revision": 2, "plate_id": 3}
        self.assertEqual(self.client.post(endpoint + "/plates", json=third).status_code, 200)
        occupied = self.client.request("DELETE", endpoint + "/plates", json={"revision": 2, "plate_id": 2})
        self.assertEqual(occupied.status_code, 409)
        removed = self.client.request("DELETE", endpoint + "/plates", json=third)
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(removed.json()["reserved_plate_ids"], [2])

    def test_failed_addition_keeps_the_previous_layout_and_allows_retry(self):
        cube = trimesh.creation.box(extents=[10, 10, 10]).export(file_type="stl")
        endpoint = self.create({"model": ("first.stl", cube)}, "Без поддержек")
        initial = self.state(endpoint, "review")["result"]
        self.assertEqual(initial["plan_number"], 1)
        second = {"revision": 1, "plate_id": 2}
        self.assertEqual(self.client.post(endpoint + "/plates", json=second).status_code, 200)
        failed = self.client.post(endpoint + "/models", data=second, files={"model": ("broken.stl", b"broken")})
        self.assertEqual(failed.status_code, 202)
        state = self.state(endpoint, "review")
        self.assertEqual(state["revision"], 1)
        self.assertEqual(state["error"]["failed_revision"], 2)
        self.assertEqual(state["result"], initial)
        self.assertEqual(state["models"], ["first.stl"])
        archive = self.jobs / state["job_id"] / "rev-2" / "failed-uploads" / "source-2.stl"
        self.assertEqual(archive.read_bytes(), b"broken")
        retry = self.client.post(endpoint + "/models", data=second,
                                 files={"model": ("second.stl", cube)})
        self.assertEqual(retry.status_code, 202)
        state = self.state(endpoint, "review")
        self.assertEqual((state["revision"], state["result"]["plan_number"]), (3, 2))
        self.assertEqual(state["models"], ["first.stl", "second.stl"])
        self.assertEqual([plate["id"] for plate in state["result"]["plates"]], [1, 2])

    def test_editor_after_failed_upload_and_cross_plate_move(self):
        cube = trimesh.creation.box(extents=[9, 12, 4]).export(file_type="stl")
        endpoint = self.create({"model": ("first.stl", cube)}, "Покрепче")
        self.client.post(endpoint + "/models", data={"revision": 1}, files={"model": ("second.stl", cube)})
        state = self.state(endpoint, "review")
        self.assertIn("second.stl", state["activity"])
        self.client.post(endpoint + "/models", data={"revision": 2}, files={"model": ("broken.stl", b"broken")})
        self.assertEqual(self.state(endpoint, "review")["revision"], 2)
        response = self.client.post(endpoint + "/plates", json={"revision": 2, "plate_id": 2})
        self.assertEqual(response.status_code, 200, response.text)
        change = {"revision": 2, "instance_id": "1-0", "plate_id": 2, "x_mm": 97, "y_mm": 54, "rotation_deg": 40}
        response = self.client.post(endpoint + "/placement", json=change)
        self.assertEqual(response.status_code, 200, response.text)
        result = self.state(endpoint, "review")
        first, second = result["result"]["project"]["orientation"]["parts"]
        self.assertEqual(first, state["result"]["project"]["orientation"]["parts"][0])
        self.assertEqual(second["plate_id"], 2)
        left, bottom, right, top = second["bounds_xy_mm"]
        np.testing.assert_allclose([(left + right) / 2, (bottom + top) / 2], [97, 54])
        self.assertTrue(second["manual_position"])

    def test_single_plate_from_legacy_project_can_be_selected_and_moved(self):
        cube = trimesh.creation.box(extents=[9, 12, 4]).export(file_type="stl")
        endpoint = self.create({"model": ("legacy.stl", cube)}, "Без поддержек")
        state = self.state(endpoint, "review")
        folder = self.jobs / state["job_id"]
        del state["result"]["plates"]
        project = read_json(folder / "rev-1" / "project.json")
        for key in ("model_id", "name", "instance_id", "copy_number", "plate_id"):
            project["orientation"].pop(key)
        state["result"]["project"] = project
        save_json(folder / "status.json", state)
        save_json(folder / "rev-1" / "project.json", project)
        restored = self.state(endpoint, "review")["result"]
        self.assertEqual(restored["plates"][0]["preview_parts"], [{"id": "0-0", "faces": 12}])
        response = self.client.post(endpoint + "/placement", json={
            "revision": 1, "instance_id": "0-0", "plate_id": 2, "x_mm": 80, "y_mm": 100,
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn(1, response.json()["reserved_plate_ids"])
        self.assertEqual(response.json()["result"]["project"]["orientation"]["plate_id"], 2)

    def test_dense_mesh_decision_restores_previous_revision(self):
        cube = trimesh.creation.box(extents=[10, 10, 10]).export(file_type="stl")
        endpoint = self.create({"model": ("first.stl", cube)}, "Без поддержек")
        original = self.state(endpoint, "review")

        def binary_stl(count):
            # Only the preflight is under test here. The workflow is mocked
            # separately so the declared face count need not describe a solid.
            return bytes(80) + count.to_bytes(4, "little") + bytes(50 * count)

        workflow = AsyncMock(return_value=original["result"])
        with patch("main.run_workflow", workflow):
            response = self.client.post(endpoint + "/models", data={"revision": 1},
                                        files={"model": ("dense.stl", binary_stl(700_000))})
            self.assertEqual(response.status_code, 202)
            waiting = self.state(endpoint, "awaiting_complexity")
            self.assertEqual(waiting["complexity_warning"], [{"model_id": 1, "name": "dense.stl", "faces": 700_000}])
            self.assertEqual(self.client.post(endpoint + "/approve", json={"revision": 2}).status_code, 409)
            workflow.assert_not_awaited()
            response = self.client.post(endpoint + "/complexity", json={"revision": 2, "accept": False})
            self.assertEqual(response.status_code, 202)
            restored = self.state(endpoint, "review")
            self.assertEqual(restored["revision"], 1)
            self.assertEqual(restored["result"], original["result"])
            self.assertEqual(restored["models"], original["models"])
            self.assertEqual(self.client.post(endpoint + "/complexity", json={"revision": 2, "accept": True}).status_code, 409)

            response = self.client.post(endpoint + "/models", data={"revision": 1},
                                        files={"model": ("dense.stl", binary_stl(250_000))})
            self.assertEqual(response.status_code, 202)
            self.assertEqual(self.state(endpoint, "awaiting_complexity")["revision"], 3)
            self.assertEqual(self.client.post(endpoint + "/complexity", json={"revision": 3, "accept": True}).status_code, 202)
            self.assertEqual(self.state(endpoint, "review")["revision"], 3)
            workflow.assert_awaited_once()

            endpoint = self.create({"model": ("over.stl", binary_stl(700_001))}, "Без поддержек")
            self.assertEqual(self.state(endpoint, "failed")["error"]["code"], "MODEL_TOO_COMPLEX")
            workflow.assert_awaited_once()

            endpoint = self.create({"model": ("dense.stl", binary_stl(250_000))}, "Без поддержек")
            self.state(endpoint, "awaiting_complexity")
            self.assertEqual(self.client.post(endpoint + "/complexity", json={"revision": 1, "accept": False}).status_code, 202)
            self.state(endpoint, "cancelled")
            workflow.assert_awaited_once()
