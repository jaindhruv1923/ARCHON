import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

repo_root = Path(__file__).resolve().parent.parent
service_dir = repo_root / "services" / "orchestrator_service"
if str(service_dir) not in sys.path:
    sys.path.insert(0, str(service_dir))
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from fastapi.testclient import TestClient
from app.main import app, normalize_workspace_path, get_active_git_branch

class TestOrchestratorMain(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        if self.temp_dir is not None:
            self.temp_dir.cleanup()

    def test_normalize_workspace_path(self):
        res = normalize_workspace_path("subfolder/file.txt")
        self.assertIsInstance(res, Path)

    def test_normalize_workspace_path_relative_dots(self):
        res = normalize_workspace_path("./folder/../folder/file.txt")
        self.assertIsInstance(res, Path)

    @patch("subprocess.run")
    def test_get_active_git_branch_success(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="feature/test-branch\n")
        branch = get_active_git_branch(self.temp_path)
        self.assertEqual(branch, "feature/test-branch")

    @patch("subprocess.run")
    def test_get_active_git_branch_failure(self, mock_run):
        mock_run.side_effect = Exception("git failed")
        branch = get_active_git_branch(self.temp_path)
        self.assertEqual(branch, "main")

    @patch("subprocess.run")
    def test_get_active_git_branch_non_zero_exit(self, mock_run):
        mock_run.return_value = MagicMock(returncode=128, stdout="")
        branch = get_active_git_branch(self.temp_path)
        self.assertEqual(branch, "main")

    @patch("httpx.AsyncClient.get")
    def test_health_endpoint(self, mock_get):
        async def mock_resp(*args, **kwargs):
            mock_res = MagicMock()
            mock_res.status_code = 200
            return mock_res

        mock_get.side_effect = mock_resp
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("status", data)
        self.assertIn("services", data)

    @patch("httpx.AsyncClient.get")
    def test_get_models_endpoint(self, mock_get):
        async def mock_resp(*args, **kwargs):
            mock_res = MagicMock()
            mock_res.status_code = 200
            mock_res.json.return_value = {"models": [{"name": "gemma3:4b"}]}
            return mock_res

        mock_get.side_effect = mock_resp
        response = self.client.get("/api/models")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("models", data)

    @patch("httpx.AsyncClient.get")
    def test_get_models_endpoint_connection_error(self, mock_get):
        async def mock_resp(*args, **kwargs):
            raise Exception("Connection error")

        mock_get.side_effect = mock_resp
        response = self.client.get("/api/models")
        self.assertGreaterEqual(response.status_code, 400)

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_file_operations(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path
        mock_root.startswith.side_effect = lambda s: str(self.temp_path).startswith(str(s))

        res_create = self.client.post("/api/workspace/create", json={"path": "test.txt", "is_directory": False})
        self.assertEqual(res_create.status_code, 200)

        res_save = self.client.post("/api/workspace/file", json={"path": "test.txt", "content": "hello world"})
        self.assertEqual(res_save.status_code, 200)

        res_read = self.client.get("/api/workspace/file?path=test.txt")
        self.assertEqual(res_read.status_code, 200)
        self.assertEqual(res_read.json()["content"], "hello world")

        res_rename = self.client.post("/api/workspace/rename", json={"old_path": "test.txt", "new_path": "renamed.txt"})
        self.assertEqual(res_rename.status_code, 200)

        res_delete = self.client.post("/api/workspace/delete", json={"path": "renamed.txt"})
        self.assertEqual(res_delete.status_code, 200)

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_create_directory(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path

        res_create = self.client.post("/api/workspace/create", json={"path": "new_folder", "is_directory": True})
        self.assertEqual(res_create.status_code, 200)
        self.assertTrue((self.temp_path / "new_folder").is_dir())

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_read_non_existent_file(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path

        res_read = self.client.get("/api/workspace/file?path=missing_file.txt")
        self.assertGreaterEqual(res_read.status_code, 400)

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_delete_non_existent_file(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path

        res_delete = self.client.post(" /api/workspace/delete", json={"path": "non_existent.txt"})
        self.assertGreaterEqual(res_delete.status_code, 400)

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_rename_non_existent_file(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path

        res_rename = self.client.post("/api/workspace/rename", json={"old_path": "missing.txt", "new_path": "target.txt"})
        self.assertGreaterEqual(res_rename.status_code, 400)

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_save_invalid_path(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path
        mock_root.startswith.side_effect = lambda s: str(self.temp_path).startswith(str(s))

        res_save = self.client.post("/api/workspace/file", json={"path": "../outside.txt", "content": "malicious"})
        self.assertGreaterEqual(res_save.status_code, 400)

    def test_normalize_workspace_path_absolute_input(self):
        abs_path = str(self.temp_path / "file.txt")
        res = normalize_workspace_path(abs_path)
        self.assertIsInstance(res, Path)

    @patch("subprocess.run")
    def test_get_active_git_branch_empty_stdout(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0, stdout="   \n")
        branch = get_active_git_branch(self.temp_path)
        self.assertEqual(branch, "main")

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_workspace_create_existing_path_edge_case(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path
        mock_root.startswith.side_effect = lambda s: str(self.temp_path).startswith(str(s))

        res_create = self.client.post("/api/workspace/create", json={"path": "dup.txt", "is_directory": False})
        self.assertEqual(res_create.status_code, 200)
        res_create_again = self.client.post("/api/workspace/create", json={"path": "dup.txt", "is_directory": False})
        self.assertGreaterEqual(res_create_again.status_code, 200)

    def test_open_workspace_project_not_found(self):
        res = self.client.post("/api/workspace/open-project", json={"path": "/non/existent/path/xyz123", "create_if_missing": False})
        self.assertEqual(res.status_code, 400)

    def test_terminal_exec_empty_command(self):
        res = self.client.post("/api/terminal/exec", json={"command": "  "})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["stdout"], "")
        self.assertEqual(data["exit_code"], 0)

    @patch("app.main.ACTIVE_WORKSPACE_ROOT")
    def test_apply_agent_edit_access_denied(self, mock_root):
        mock_root.__truediv__.side_effect = lambda p: (self.temp_path / p).resolve()
        mock_root.__str__.return_value = str(self.temp_path)
        mock_root.name = self.temp_path.name
        mock_root.resolve.return_value = self.temp_path
        mock_root.startswith.side_effect = lambda s: str(self.temp_path).startswith(str(s))

        res = self.client.post("/api/agent/apply-edit", json={"path": "../outside.txt", "content": "test"})
        self.assertEqual(res.status_code, 403)

if __name__ == "__main__":
    unittest.main()
