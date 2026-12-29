"""Run with the GPU environment, which includes OpenCV and SciPy."""
import tempfile
import unittest
from pathlib import Path
from importlib.util import find_spec

@unittest.skipUnless(all(find_spec(k) for k in ("cv2","scipy","PIL","plyfile")), "GPU environment required")
class OrientationTest(unittest.TestCase):
    def test_only_small_distant_components_are_filtered(self):
        import numpy as np
        from worker.isolate import distant_fragments
        points = np.random.default_rng(0).uniform(-1,1,(1000,3))
        far = np.full((20,3), 5.0)
        result = distant_fragments(np.vstack([points,far]))
        self.assertFalse(result[:1000].any())
        self.assertTrue(result[1000:].all())
        self.assertFalse(distant_fragments(np.vstack([points,far,far])).any())
        self.assertFalse(distant_fragments(np.vstack([points,far*.23])).any())

    def test_masks_land_back_in_sensor_coordinates(self):
        import numpy as np
        from PIL import Image
        from worker.isolate import mask_image, camera_up

        class RedChannel:
            def setInput(self, arr):
                self.arr = arr
            def forward(self):
                return self.arr[:, :1]

        raw = np.zeros((320,320,3), dtype=np.uint8)
        raw[30:90,100:160,0] = 255
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"capture.png"
            for code in range(1,9):
                exif = Image.Exif()
                exif[274] = code
                Image.fromarray(raw).save(path, exif=exif)
                np.testing.assert_array_equal(mask_image(RedChannel(),path)>128, raw[:,:,0]>128)
                axes = [(0,-1),(0,-1),(0,1),(0,1),(-1,0),(-1,0),(1,0),(1,0)]
                camera = dict(img_name=path.name, rotation=np.eye(3))
                np.testing.assert_array_equal(camera_up(camera,path.parent)[:2], axes[code-1])
