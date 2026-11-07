import unittest

from novamind.ai.text import IDENTITY_Q, clean_latex, fix_identity, split_message


class CleanLatexTests(unittest.TestCase):
    def test_fraction_sqrt_and_delimiters(self):
        self.assertEqual(clean_latex(r"\(\frac{1}{2} + \sqrt{5}\)"), "1/2 + √5")

    def test_infinity_is_not_mangled_by_in_symbol(self):
        self.assertEqual(clean_latex(r"x \to \infty"), r"x \to ∞")
        self.assertEqual(clean_latex(r"a \in B"), "a ∈ B")

    def test_comparison_symbols(self):
        self.assertEqual(clean_latex(r"a \leq b \geq c \neq d"), "a ≤ b ≥ c ≠ d")

    def test_left_command_is_not_turned_into_le(self):
        self.assertIn(r"\left", clean_latex(r"\left( x \right)"))

    def test_superscripts_and_subscripts(self):
        self.assertEqual(clean_latex("x^2 + y^{10}"), "x² + y¹⁰")
        self.assertEqual(clean_latex("a_1 + b_{12}"), "a₁ + b₁₂")

    def test_text_command_and_headers(self):
        self.assertEqual(clean_latex(r"\text{hello}"), "hello")
        self.assertEqual(clean_latex("### Title\nbody"), "Title\nbody")

    def test_plain_text_unchanged(self):
        self.assertEqual(clean_latex("Hello, world!"), "Hello, world!")


class IdentityTests(unittest.TestCase):
    def test_fix_identity_replaces_vendor_names(self):
        self.assertEqual(fix_identity("I am ChatGPT by OpenAI"), "I am NovaMind AI by Naren")
        self.assertEqual(fix_identity("I'm GPT-4"), "I'm NovaMind AI")

    def test_identity_question_detection(self):
        for q in ("Who are you?", "which model are you", "tum kaun ho", "kisne banaya tumhe?"):
            self.assertIsNotNone(IDENTITY_Q.search(q), q)
        for q in ("Explain photosynthesis", "difference between ChatGPT and Gemini"):
            self.assertIsNone(IDENTITY_Q.search(q), q)


class SplitMessageTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(split_message("hello"), ["hello"])

    def test_empty_text_gets_placeholder(self):
        self.assertEqual(split_message(""), ["(empty reply)"])

    def test_long_text_without_newlines_is_cut_at_limit(self):
        chunks = split_message("a" * 9000, 4000)
        self.assertEqual([len(c) for c in chunks], [4000, 4000, 1000])
        self.assertEqual("".join(chunks), "a" * 9000)

    def test_prefers_newline_boundaries(self):
        text = ("x" * 3000) + "\n" + ("y" * 3000)
        chunks = split_message(text, 4000)
        self.assertEqual(chunks, ["x" * 3000, "y" * 3000])

    def test_every_chunk_within_limit(self):
        text = "\n".join("line %d" % i for i in range(2000))
        for chunk in split_message(text, 500):
            self.assertLessEqual(len(chunk), 500)


if __name__ == "__main__":
    unittest.main()
