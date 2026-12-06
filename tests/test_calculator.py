import unittest
from saber.tools.calculator import calculate


class TestCalculator(unittest.TestCase):
    def test_basic_arithmetic(self):
        self.assertEqual(calculate("2 + 3 * 4"), "14")
        self.assertEqual(calculate("2^10"), "1024")
        self.assertEqual(calculate("sqrt(144)"), "12")

    def test_implicit_multiplication_and_formatting(self):
        self.assertEqual(calculate("2(3 + 4)"), "14")
        self.assertEqual(calculate("1,000 + 250"), "1250")
        self.assertEqual(calculate("3 x 10^2"), "300")
        self.assertEqual(calculate(r"2 \times 10^{-3} + \sqrt{9}"), "3.002")
        self.assertEqual(calculate("ln(e)"), "1")

    def test_safety_limits(self):
        self.assertTrue(calculate("9**99999").startswith("Error:"))
        self.assertTrue(calculate("__import__('os').system('echo hi')").startswith("Error:"))


if __name__ == "__main__":
    unittest.main()
