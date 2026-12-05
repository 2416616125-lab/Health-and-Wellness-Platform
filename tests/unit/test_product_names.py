import json
import unittest
from pathlib import Path

from health_qa.domain.product_names import ProductIdentity, registration_codes, resolve_name


class ProductNameTest(unittest.TestCase):
    def test_project_name_inventory(self):
        fixture_path = Path(__file__).parents[1] / "fixtures" / "product_names_eval.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        products = tuple(ProductIdentity(name, "drug") for name in fixture["graph_names"])
        for case in fixture["cases"]:
            with self.subTest(term=case["name"], identifier=case.get("identifier")):
                resolved = resolve_name(
                    case["name"], products, identifier=case.get("identifier", ""),
                    qualifiers=tuple(case.get("qualifiers", ())), search_terms=tuple(case.get("search_terms", ())),
                )
                if "selected" in case:
                    self.assertEqual(resolved.status, "ok")
                    self.assertEqual(resolved.selected.name, case["selected"])
                else:
                    self.assertIsNone(resolved.selected)
                    expected = set(case["candidates"])
                    actual = {item.name for item in resolved.candidates}
                    if not expected or case.get("exclusive"):
                        self.assertEqual(actual, expected)
                    else:
                        self.assertTrue(expected <= actual)

    def test_same_name_with_distinct_registration_numbers_stays_ambiguous(self):
        products = (
            ProductIdentity("样例片", "drug", "国药准字H12345678"),
            ProductIdentity("样例片", "drug", "国药准字H87654321"),
        )
        result = resolve_name("样例片", products)
        self.assertEqual(result.status, "clarification_required")
        self.assertEqual(len(result.candidates), 2)
        self.assertEqual(resolve_name("样例片", products, identifier="H87654321").selected, products[1])

    def test_preserve_structural_markers_and_distinct_codes(self):
        products = (ProductIdentity("氨基酸配方(4:1)片", "drug"), ProductIdentity("氨基酸配方(41)片", "drug"))
        self.assertEqual(resolve_name("氨基酸配方（４：１）片", products).selected, products[0])
        self.assertEqual(registration_codes("第一个国药准字Ｈ１２３４５６７８，第二个是食健备 G202551000164"),
                         ("国药准字h12345678", "食健备g202551000164"))
