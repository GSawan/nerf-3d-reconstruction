import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from worker.calibrated import match_capture

class CalibratedCaptureTests(unittest.TestCase):
    def test_exact_hashes_not_filenames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            photos = root/"input"
            ref = root/"data"/"lego"
            photos.mkdir()
            (ref/"test").mkdir(parents=True)
            frames = []
            for i in range(6):
                data = bytes([i])*20
                (ref/"test"/f"r_{i}.png").write_bytes(data)
                (photos/f"renamed_{i}.png").write_bytes(data)
                frames.append(dict(file_path=f"./test/r_{i}", transform_matrix=[[i]]))
            (ref/"transforms_test.json").write_text(json.dumps(dict(camera_angle_x=.7, frames=frames)))
            manifest = match_capture(photos,root/"data")
            self.assertEqual(len(manifest["frames"]),6)
            self.assertEqual(manifest["frames"][3]["transform_matrix"],[[3]])
            (photos/"renamed_3.png").write_bytes(b"changed image bytes!!")
            self.assertIsNone(match_capture(photos,root/"data"))
