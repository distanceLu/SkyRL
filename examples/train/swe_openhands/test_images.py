import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from .images import build_or_resume


class TestBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name) / "job"
        self.builder = Mock(api_url="http://localhost")
        self.builder.session.hooks = {"response": []}
        self.submit = Mock()

    def run_build(self):
        return build_or_resume(self.builder, self.submit, "tag", self.job, TimeoutError)

    def test_resume_after_timeout(self):
        def submit():
            post = Mock(ok=True, url="http://localhost/build")
            post.request.method = "POST"
            post.json.return_value = {"build_id": "id"}
            self.builder.session.hooks["response"][0](post)
            raise TimeoutError("Build timed out after 30 minutes")

        self.submit.side_effect = submit
        status = self.builder.session.get.return_value
        status.json.side_effect = [{"status": "IN_PROGRESS"}, {"status": "SUCCESS", "image": "tag"}]
        with patch("time.sleep"):
            self.assertEqual(self.run_build(), "tag")
        self.submit.assert_called_once()
        self.assertEqual(self.builder.session.get.call_count, 2)
        self.assertFalse(self.job.exists())
        self.assertEqual(self.builder.session.hooks["response"], [])

    def test_resume_on_restart(self):
        self.job.write_text("id")
        self.builder.session.get.return_value.json.return_value = {"status": "SUCCESS", "image": "tag"}
        self.assertEqual(self.run_build(), "tag")
        self.submit.assert_not_called()

    def test_real_failure_propagates(self):
        self.job.write_text("id")
        self.builder.session.get.return_value.json.return_value = {"status": "FAILURE"}
        with self.assertRaisesRegex(RuntimeError, "FAILURE"):
            self.run_build()
        self.submit.assert_not_called()

    def test_runtime_restarted(self):
        self.job.write_text("id")
        self.builder.session.get.return_value.status_code = 404
        self.builder.image_exists.return_value = True
        self.assertEqual(self.run_build(), "tag")
        self.submit.assert_not_called()

    def test_failed_build_is_not_resumed_on_retry(self):
        self.job.write_text("failed")
        self.builder.session.get.return_value.json.return_value = {
            "status": "FAILURE", "logs": "lookup registry: no such host\nERROR: failed to build"
        }
        with self.assertRaisesRegex(RuntimeError, "no such host"):
            self.run_build()
        self.assertFalse(self.job.exists())
        self.submit.return_value = "tag"
        self.assertEqual(self.run_build(), "tag")
        self.submit.assert_called_once()

    def test_lost_poll_preserves_job(self):
        self.job.write_text("running")
        self.builder.session.get.side_effect = ConnectionError("disconnected")
        with self.assertRaises(ConnectionError):
            self.run_build()
        self.assertEqual(self.job.read_text(), "running")
        self.submit.assert_not_called()
