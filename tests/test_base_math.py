import unittest

from base_math import convert_integer, format_integer, parse_integer


class BaseMathTests(unittest.TestCase):
    def test_round_trip_supported_bases(self):
        for base, numeral in ((2, "101101"), (10, "45"), (12, "39"), (60, "0:45")):
            with self.subTest(base=base):
                number = parse_integer(numeral, base)
                self.assertEqual(parse_integer(format_integer(number, base), base), number)

    def test_conversions(self):
        self.assertEqual(convert_integer("101101", 2, 10), "45")
        self.assertEqual(convert_integer("39", 12, 60), "45")
        self.assertEqual(convert_integer("-1:00", 60, 10), "-60")
        self.assertEqual(format_integer(3723, 60), "1:02:03")

    def test_rejects_invalid_digits_and_bases(self):
        with self.assertRaises(ValueError):
            parse_integer("2", 2)
        with self.assertRaises(ValueError):
            parse_integer("1:60", 60)
        with self.assertRaises(ValueError):
            parse_integer("10", 8)


if __name__ == "__main__":
    unittest.main()
