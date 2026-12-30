"""The build's check that the packer and the unpackers are set for the format of every
buffer the compute code takes (no card)."""

import re

import pytest

from komorebi.dsl.compile.checks import formats_held
from komorebi.dsl.compile.records import Refused

FORMATS = {"kWide": "float32", "kHalf": "bfloat16"}
RIGHT = {
    "each set before its use": """
        KM_PACK_FORMAT(kWide); pack_tile(0, kWide);
        KM_PACK_FORMAT(kHalf); pack_tile<true>(0, kHalf, 3);
        KM_UNPACK_FORMATS(kHalf, kWide); matmul_block(kWide, kHalf, 0, 0, 0);
    """,
    "both ways of an if": """
        if (km_first) { KM_PACK_FORMAT(kWide); } else { KM_PACK_FORMAT(kWide); }
        pack_tile(0, kWide);
    """,
    "a name of either half": """
        const uint32_t km_out0 = km::block_half(kHalf, kHalfPattern, km_block0);
        KM_PACK_FORMAT(km_out0); pack_tile(0, km_out0);
    """,
    "a hand-written line's own name": "pack_tile(0, my_buffer);",
}
WRONG = {
    "never set": (
        "// line 7: x\npack_tile(0, kWide);",
        "line 7: pack_tile takes kWide",
    ),
    "set for another": (
        "KM_UNPACK_FORMAT_A(kWide); copy_tile(kHalf, 0, 0);",
        "copy_tile takes kHalf (bfloat16) where unpack's source A is set for float32",
    ),
    "a loop's second turn": (
        """KM_PACK_FORMAT(kWide);  // line 3: results.push(
        for (uint32_t t = 0; t < 2; t++) {
            pack_tile(0, kWide); KM_PACK_FORMAT(kHalf); pack_tile(0, kHalf);
        }""",
        "pack_tile takes kWide (float32) where the packer is set for bfloat16",
    ),
    "one way of an if": (
        """KM_PACK_FORMAT(kHalf);
        if (km_first) { KM_PACK_FORMAT(kWide); }
        pack_tile(0, kWide);""",
        "pack_tile takes kWide",
    ),
    "a product's other source": (
        "KM_UNPACK_FORMATS(kHalf, kHalf); matmul_block(kWide, kHalf, 0, 0, 0);",
        "matmul_block takes kWide (float32) where unpack's source B",
    ),
}


@pytest.mark.parametrize("text", RIGHT.values(), ids=RIGHT)
def test_a_buffer_taken_in_its_own_format_passes(text):
    formats_held.checked_part("Some", text, FORMATS)


@pytest.mark.parametrize("text, said", WRONG.values(), ids=WRONG)
def test_a_buffer_taken_in_another_format_is_refused(text, said):
    with pytest.raises(Refused, match=re.escape(said)):
        formats_held.checked_part("Some", text, FORMATS)
