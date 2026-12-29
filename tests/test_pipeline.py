import asyncio
from contextlib import closing
import io
import json
import os
from pathlib import Path
import struct
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from fastapi import HTTPException, UploadFile
from backend import main
from worker.pipeline import best_model, PipelineError, database_stats, extract_features, align_cameras, match_features, training_scale, write_status, train_model, complete_gaussian_ply
from worker.queue_lock import exclusive_jobs_directory


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, REPIX_JOBS_DIR=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def test_plateau_requires_four_stable_late_windows(self):
        from worker.adaptive import plateau
        self.assertFalse(plateau([.1]*4, 3400, 4000))
        self.assertFalse(plateau([.1]*3, 3600, 4000))
        self.assertFalse(plateau([.15,.12,.11,.1], 3600, 4000))
        self.assertTrue(plateau([.1,.1001,.1,.1], 3600, 4000))
        self.assertFalse(plateau([.1]*4, 4000, 4000))

    def test_control_and_retry_only_once(self):
        from worker.pipeline import run_stage_command, JobCancelled
        folder = self.root / "job_control"
        (folder / "input").mkdir(parents=True)
        settings = dict(iterations=4000, resolution=2, sh_degree=3, mode="object")
        (folder / "settings.json").write_text(json.dumps(settings))
        main.write_status_atomic(folder/"status.json", dict(status="running",stage="training"))
        main.control_job(folder.name, "pause")
        self.assertTrue((folder/"pause.request").exists())
        main.control_job(folder.name, "resume")
        self.assertFalse((folder/"pause.request").exists())
        main.control_job(folder.name, "cancel")
        with self.assertRaises(JobCancelled):
            run_stage_command("training", ["never-launch"], log_path=folder/"pipeline.log")
        main.write_status_atomic(folder/"status.json", dict(status="cancelled",stage="training"))
        with patch.object(main, "ensure_worker_started"), patch.object(main._job_queue, "put") as put:
            main.control_job(folder.name, "retry")
            self.assertFalse((folder/"cancel.request").exists())
            with self.assertRaises(HTTPException):
                main.control_job(folder.name, "retry")
            put.assert_called_once()

    def sparse(self, name, registered, points):
        folder = self.root / name
        folder.mkdir()
        for key, val in [("images", registered), ("points3D", points), ("cameras", 1)]:
            (folder / (key+".bin")).write_bytes(struct.pack("<Q", val))
        return folder

    def test_select_largest_registered_component(self):
        self.sparse("0", 2, 900)
        self.sparse("1", 51, 250)
        self.sparse("2", 10, 500)
        self.assertEqual(best_model(self.root), (self.root / "1", 51))

    def test_partial_or_invalid_model(self):
        self.sparse("0", 2, 125)
        self.sparse("1", 8, 0)
        (self.sparse("2", 90, 50) / "images.bin").write_bytes(b"")
        with self.assertRaises(PipelineError):
            best_model(self.root)

    def make_feature_db(self, path, count, pairs=0):
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE keypoints (rows INTEGER)")
            db.executemany("INSERT INTO keypoints VALUES (?)", [(100,)] * count)
            db.execute("CREATE TABLE cameras (width INTEGER, height INTEGER)")
            db.execute("INSERT INTO cameras VALUES (6000, 4000)")
            db.execute("CREATE TABLE matches (rows INTEGER)")
            db.execute("CREATE TABLE two_view_geometries (rows INTEGER)")
            db.executemany("INSERT INTO two_view_geometries VALUES (?)", [(50,)] * pairs)

    def test_gpu_silent_partial_features_retry_on_cpu(self):
        log = self.root / "pipeline.log"
        def extract(stage, cmd, **kwargs):
            path = Path(cmd[cmd.index("--database_path")+1])
            gpu = cmd[cmd.index("--FeatureExtraction.use_gpu")+1] == "1"
            self.assertEqual(cmd[cmd.index("--FeatureExtraction.max_image_size")+1], "1600")
            self.make_feature_db(path, 20 if gpu else 80)
        with patch("worker.pipeline.run_stage_command", side_effect=extract):
            database, stats = extract_features(Path("colmap"), self.root, self.root, 80, log)
        self.assertEqual(database.name, "database_cpu.db")
        self.assertEqual(stats["features"], 80)
        self.assertEqual(stats["longest"], 6000)

    def test_no_features_stops_before_mapper(self):
        def extract(stage, cmd, **kwargs):
            self.make_feature_db(Path(cmd[cmd.index("--database_path")+1]), 0)
        with patch("worker.pipeline.run_stage_command", side_effect=extract):
            with self.assertRaises(PipelineError) as error:
                extract_features(Path("colmap"), self.root, self.root, 80, self.root/"log")
        self.assertEqual(error.exception.stage, "colmap_features")

    def test_match_cpu_recovery(self):
        path = self.root / "db.sqlite"
        self.make_feature_db(path, 80)
        def matcher(stage, cmd, **kwargs):
            if cmd[cmd.index("--FeatureMatching.use_gpu")+1] == "0":
                with closing(sqlite3.connect(path)) as db, db:
                    db.execute("INSERT INTO two_view_geometries VALUES (120)")
        with patch("worker.pipeline.run_stage_command", side_effect=matcher) as runner:
            match_features(Path("colmap"), path, self.root/"log")
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(database_stats(path)["pairs"], 1)

    def test_preserve_partial_and_choose_better_retry(self):
        def mapper(stage, cmd, **kwargs):
            out = Path(cmd[cmd.index("--output_path")+1])
            component = out / "0"
            component.mkdir()
            for name, val in (("images", 20 if out.name == "sparse" else 12), ("cameras", 1), ("points3D", 300)):
                (component / (name+".bin")).write_bytes(struct.pack("<Q", val))
        with patch("worker.pipeline.run_stage_command", side_effect=mapper) as runner:
            model, registered = align_cameras(Path("colmap"), self.root/"db", self.root, self.root, 80, self.root/"log")
        self.assertEqual(runner.call_count, 2)
        self.assertEqual(registered, 20)
        self.assertEqual(model.parent.name, "sparse")

    def test_training_scale_limits_large_inputs(self):
        self.assertEqual(training_scale(6000, 8, 4000), (1500, 2))
        self.assertEqual(training_scale(6000, 1, 4000), (800, 1))
        self.assertEqual(training_scale(800, 2, 4000), (800, 2))

    def test_partial_coverage_is_preserved_in_status(self):
        (self.root/"coverage.json").write_text(json.dumps(dict(registered=20, total=80, partial=True,
            features_extracted=80, coverage_warning="Partial reconstruction")))
        write_status(self.root/"status.json", status="completed", stage="completed",
            progress_percent=100, started_at="now", input_image_count=80, output_ply="model.ply")
        data = json.loads((self.root/"status.json").read_text())
        self.assertTrue(data["partial"])
        self.assertEqual(data["registered"],20)
        self.assertEqual(data["features_extracted"],80)

    def write_gaussian(self, file):
        file.parent.mkdir(parents=True, exist_ok=True)
        properties = ["x", "y", "z", "opacity", "scale_0", "rot_0"]
        header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n" + "".join("property float "+name+"\n" for name in properties) + "end_header\n"
        file.write_bytes(header.encode("ascii") + struct.pack("<6f", 1,2,3,4,5,6))

    def test_postprocessing_fallback_keeps_unfiltered_scene(self):
        from argparse import Namespace
        from worker.pipeline import finish_aligned
        job = self.root/"job_recover"
        trained = job/"gs_output/point_cloud/iteration_3600/point_cloud.ply"
        self.write_gaussian(trained)
        (job/"gs_output/cameras.json").write_text("[]")
        (job/"gs_output/converged.txt").write_text("3600")
        (job/"settings.json").write_text('{"mode":"object"}')
        (job/"coverage.json").write_text(json.dumps(dict(
            training_target=4000, training_steps=3600, training_divisor=4)))
        (job/"title.json").write_text("{")
        def stage(name, *args, **kwargs):
            if name == "isolating":
                raise PipelineError(name, "no consistent subject")
        with patch("worker.pipeline.run_stage_command", side_effect=stage), patch("worker.pipeline.train_model") as train:
            final = finish_aligned(Namespace(iterations=4000, object=True), job,
                Path("python"), Path("train.py"), 2, job/"log", lambda *_: None)
            train.assert_not_called()
        self.assertEqual(final.read_bytes(), trained.read_bytes())
        write_status(job/"status.json", status="completed", stage="completed",
            progress_percent=100, started_at="now", input_image_count=30)
        status = main.get_job(job.name)
        self.assertEqual(status["mode"], "scene")
        self.assertEqual(status["training_divisor"], 4)
        self.assertIn("full scene", status["isolation_warning"])
        self.assertFalse(status["viewer_ready"])
        self.assertEqual(main.download_original(job.name).path, trained)
        trained.write_bytes(b"ply")
        with self.assertRaises(HTTPException):
            main.download_original(job.name)

    def test_failed_packaging_does_not_report_web_success(self):
        from argparse import Namespace
        from worker.pipeline import finish_aligned
        job = self.root/"job_package"
        trained = job/"gs_output/point_cloud/iteration_4000/point_cloud.ply"
        self.write_gaussian(trained)
        (job/"gs_output/cameras.json").write_text("[]")
        (job/"coverage.json").write_text("{}")
        with patch("worker.pipeline.run_stage_command", side_effect=PipelineError("packaging","disk full")):
            with self.assertRaises(PipelineError):
                finish_aligned(Namespace(iterations=4000, object=False), job,
                    Path("python"), Path("train.py"), 2, job/"log", lambda *_: None)
        self.assertTrue(complete_gaussian_ply(trained))

    def test_reject_truncated_ply(self):
        file = self.root/"cloud.ply"
        self.write_gaussian(file)
        self.assertTrue(complete_gaussian_ply(file))
        file.write_bytes(file.read_bytes()[:-1])
        self.assertFalse(complete_gaussian_ply(file))

    def test_training_retries_and_preserves_full_export(self):
        def run(stage, cmd, **kwargs):
            target = Path(cmd[cmd.index("-m")+1])
            target.mkdir()
            (target/"cameras.json").write_text("[]")
            if target.name == "gs_output":
                self.write_gaussian(target/"point_cloud/iteration_3000/point_cloud.ply")
                raise PipelineError("training","native crash")
            self.write_gaussian(target/"point_cloud/iteration_4000/point_cloud.ply")
        with patch("worker.pipeline.run_stage_command", side_effect=run):
            file, steps, divisor = train_model(Path("python"), Path("train.py"), self.root, self.root,4000,2,3,self.root/"log")
        self.assertTrue(complete_gaussian_ply(file))
        self.assertEqual((steps,divisor),(4000,4))
        self.assertTrue((self.root/"gs_output_first/point_cloud/iteration_3000/point_cloud.ply").exists())

    def test_native_failure_after_final_save_does_not_discard_model(self):
        def run(stage, cmd, **kwargs):
            target = Path(cmd[cmd.index("-m")+1])
            target.mkdir()
            (target/"cameras.json").write_text("[]")
            self.write_gaussian(target/"point_cloud/iteration_4000/point_cloud.ply")
            raise PipelineError("training","native shutdown")
        with patch("worker.pipeline.run_stage_command", side_effect=run) as runner:
            file, steps, divisor = train_model(Path("python"),Path("train.py"),self.root,self.root,4000,2,3,self.root/"log")
        self.assertEqual(runner.call_count,1)
        self.assertEqual((steps,divisor),(4000,2))
        self.assertTrue(complete_gaussian_ply(file))

    def test_training_recovers_best_checkpoint_if_both_attempts_fail(self):
        def run(stage, cmd, **kwargs):
            target = Path(cmd[cmd.index("-m")+1])
            target.mkdir()
            (target/"cameras.json").write_text("[]")
            self.write_gaussian(target/"point_cloud/iteration_3000/point_cloud.ply")
            raise PipelineError("training","native crash")
        with patch("worker.pipeline.run_stage_command", side_effect=run) as runner:
            file, steps, divisor = train_model(Path("python"),Path("train.py"),self.root,self.root,4000,2,3,self.root/"log")
        self.assertEqual(runner.call_count,2)
        self.assertEqual((steps,divisor),(3000,2))
        self.assertTrue(complete_gaussian_ply(file))

    def test_recovery(self):
        for status in ("running","queued","completed","failed"):
            folder = self.root / ("job_"+status)
            folder.mkdir()
            main.write_status_atomic(folder/"status.json", {"status":status})
        main.recover_jobs(self.root)
        for status in ("running","queued","completed","failed"):
            result = main.read_status(self.root / ("job_"+status))
            self.assertEqual(result["status"], "completed" if status=="completed" else "failed")
            self.assertEqual("error" in result, status in {"running","queued"})

    def test_active_worker(self):
        path = self.root/"job_live"
        path.mkdir()
        main.write_status_atomic(path/"status.json", {"status":"running"})
        with exclusive_jobs_directory(path):
            with self.assertRaises(RuntimeError):
                main.recover_jobs(self.root)
        self.assertEqual(main.read_status(path)["status"],"running")

    def test_invalid_upload_cleans_up(self):
        files = [UploadFile(filename="bad.jpg",file=io.BytesIO(b"not a photo")) for _ in range(3)]
        with self.assertRaises(HTTPException) as error:
            asyncio.run(main.create_job(files, 100, 8, 0))
        self.assertEqual(error.exception.status_code,400)
        self.assertFalse(list(self.root.iterdir()))

    def test_duplicate_names(self):
        files = [UploadFile(filename="../test.jpg",file=io.BytesIO(bytes.fromhex("ffd8ff00"))) for _ in range(3)]
        with patch.object(main, "ensure_worker_started"), patch.object(main._job_queue, "put"):
            response = asyncio.run(main.create_job(files,100,8,0))
        folder = self.root / json.loads(response.body)["job_id"] / "input"
        self.assertEqual(len(list(folder.iterdir())),3)

    def test_progress(self):
        folder = self.root / "job_progress"
        folder.mkdir()
        (folder/"pipeline.log").write_text("Training progress:  50%|## | 2000/4000 [00:32]")
        data = main.format_job_response(folder.name,dict(status="running",stage="training"))
        self.assertEqual((data["step"],data["target"]), (2000,4000))
        self.assertIsNone(data["model_url"])

    def test_web_download_requires_completion(self):
        folder = self.root / "job_export"
        folder.mkdir()
        main.write_status_atomic(folder/"status.json", {"status":"running"})
        (folder/"web.zip").write_bytes(b"partial")
        with self.assertRaises(HTTPException) as error:
            main.get_job_web(folder.name)
        self.assertEqual(error.exception.status_code,409)
        main.write_status_atomic(folder/"status.json", {"status":"completed"})
        (folder/"coverage.json").write_text('{"registered": 51}')
        result = main.get_job(folder.name)
        self.assertTrue(result["web_ready"])
        self.assertEqual(result["registered"],51)
        self.assertEqual(main.get_job_web(folder.name).path,folder/"web.zip")

    def test_missing_archive_does_not_block_ply(self):
        folder = self.root / "job_basic"
        folder.mkdir()
        (folder/"model.ply").write_bytes(b"ply")
        main.write_status_atomic(folder/"status.json", {"status":"completed"})
        self.assertFalse(main.get_job(folder.name)["web_ready"])
        self.assertEqual(main.get_job_model(folder.name).path,folder/"model.ply")
        with self.assertRaises(HTTPException) as error:
            main.get_job_web(folder.name)
        self.assertEqual(error.exception.status_code,404)


    def test_gallery_overrides_same_named_raw_scene(self):
        gallery = self.root / "gallery"
        original = self.root / "job_Buddha"
        original.mkdir()
        main.write_status_atomic(original / "status.json", {"status": "completed"})
        demo = gallery / "job_Buddha"
        demo.mkdir(parents=True)
        main.write_status_atomic(demo / "status.json", {"status": "completed", "mode": "object", "title": "Buddha"})
        (demo / "web").mkdir()
        (demo / "web" / "index.html").write_text("viewer")
        with patch.object(main, "GALLERY", gallery), patch.object(main, "get_jobs_dir", return_value=self.root):
            self.assertEqual(main.validate_job_id("job_Buddha"), demo)
            self.assertEqual(main.get_job("job_Buddha")["mode"], "object")
            self.assertEqual(main.object_asset("job_Buddha", "index.html").path, main.REPO_ROOT / "worker" / "object_viewer.html")
            self.assertEqual(main.job_folder("job_Buddha"), demo)
            self.assertEqual(len([j for j in main.list_jobs()["jobs"] if j["job_id"]=="job_Buddha"]), 1)

    def test_shared_viewer_requires_completed_job(self):
        job = self.root / "job_object"
        (job/"web").mkdir(parents=True)
        (job/"web"/"index.html").write_text("viewer")
        for status, mode in [("running", "object"), ("running", "scene")]:
            main.write_status_atomic(job/"status.json", {"status": status, "mode": mode})
            with self.assertRaises(HTTPException):
                main.object_asset(job.name, "index.html")
        main.write_status_atomic(job/"status.json", {"status": "completed", "mode": "scene"})
        self.assertEqual(main.object_asset(job.name, "index.html").media_type, "text/html")
        main.write_status_atomic(job/"status.json", {"status": "completed", "mode": "object"})
        with self.assertRaises(HTTPException):
            main.object_asset(job.name, "../status.json")
        self.assertEqual(main.object_asset(job.name, "index.html").media_type, "text/html")

    def test_invalid_reconstruction_mode(self):
        with self.assertRaises(HTTPException) as error:
            asyncio.run(main.create_job([], iterations=100, resolution=4, sh_degree=0, mode="unknown"))
        self.assertEqual(error.exception.status_code, 422)
