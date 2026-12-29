import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from fastapi import HTTPException
from backend import main


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, REPIX_JOBS_DIR=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.token = "a"*32
        self.stage, self.job = main.upload_paths(self.token)
        (self.stage/"input").mkdir(parents=True)
        self.data = dict(settings=dict(total=4,mode="scene",iterations=7000),photos=[
            dict(duplicate=i==3,flags=["low texture"] if i==1 else [],
                 size=[1920,1280],original=[6000,4000]) for i in range(4)])
        (self.stage/"manifest.json").write_text(json.dumps(self.data))
        for i in range(3):
            (self.stage/"input"/f"{i:05d}.jpg").write_bytes(b"fixture")

    def test_replay_finish_queues_once_and_retains_metadata(self):
        with patch.object(main, "ensure_worker_started"), patch.object(main._job_queue,"put") as submit:
            first = main.finish_upload(self.token)
            second = main.finish_upload(self.token)
            self.assertEqual(first,second)
            submit.assert_called_once()
        self.assertEqual(first["input_image_count"],3)
        self.assertEqual(first["flagged"],["2"])
        self.assertEqual(first["duplicates"],1)
        self.assertEqual(first["quality"],"High Quality")
        main.rename_job(self.job.name,"Orbit")
        main.write_status_atomic(self.job/"status.json",dict(status="running",stage="training"))
        status = main.get_job(self.job.name)
        self.assertEqual((status["mode"],status["quality"],status["title"]),("scene","High Quality","Orbit"))
        main.discard_upload(self.token)
        self.assertTrue(self.job.exists())

    def test_incomplete_upload(self):
        self.data["photos"].pop()
        (self.stage/"manifest.json").write_text(json.dumps(self.data))
        with self.assertRaises(HTTPException):
            main.finish_upload(self.token)
        self.assertFalse(self.job.exists())
        main.discard_upload(self.token)
        self.assertFalse(self.stage.exists())

    def test_no_path_input(self):
        with self.assertRaises(HTTPException):
            main.discard_upload("../myjob")

    def test_reject_less_than_three_unique(self):
        self.data["photos"][0]["duplicate"] = True
        (self.stage/"manifest.json").write_text(json.dumps(self.data))
        with self.assertRaises(HTTPException):
            main.finish_upload(self.token)
