import unittest

from toolpaths import read_layers


class ToolpathTest(unittest.TestCase):
    def test_reads_layer_motion_without_startup_and_retraction(self):
        layers = list(read_layers("""
G90
M83
G1 X1 Y2
G1 X15 E8
;LAYER_CHANGE
;Z:0.24
G1 X0 Y0
G1 E-2
G1 E2
G1 X5 E0.2
;TYPE:Support
G1 Y2 E0.2
;CHANGE_LAYER
;Z_HEIGHT:0.44
M82
G92 E100 X0
G91
G1 X3 E101
G0 X-1
;EXECUTABLE_BLOCK_END
G1 X50 E40
""".splitlines()))
        self.assertEqual(len(layers), 2)
        first, second = layers
        self.assertEqual(first["z_mm"], .24)
        self.assertEqual(first["extrusion"], [0, 0, 5, 0])
        self.assertEqual(first["support"], [5, 0, 5, 2])
        self.assertEqual(first["travel"], [15, 2, 0, 0])
        self.assertEqual(second["z_mm"], .44)
        self.assertEqual(second["extrusion"], [5, 2, 8, 2])
        self.assertEqual(second["travel"], [8, 2, 7, 2])

    def test_xy_arc_is_rendered_as_curve(self):
        layer, = read_layers("""
G0X0Y0
M83
;LAYER_CHANGE
;Z:0.2
G3X4Y0I2J0E1
G2X0Y0R2E1
""".splitlines())
        path = layer["extrusion"]
        self.assertGreater(len(path), 8)
        self.assertAlmostEqual(min(path[1::2]), -2, delta=.02)
        self.assertEqual(path[:2], [0, 0])
        self.assertEqual(path[-2:], [0, 0])
