"""Check staged TIPS tokenizer bytes against TensorFlow Text in the runtime environment."""

import json
import sys

import numpy as np

from meristax.language import SentencePieceTokenizer


def main() -> None:
    tokenizer = SentencePieceTokenizer(path=sys.argv[1])
    corpus, cases = json.load(sys.stdin)
    for lowercase, max_length, expected_ids, expected_mask in cases:
        ids, mask = tokenizer.encode(corpus, max_length=max_length, lowercase=lowercase)
        settings = f"lowercase={lowercase}, max_length={max_length}"
        np.testing.assert_array_equal(
            ids, expected_ids, err_msg=f"Token IDs ({settings})"
        )
        np.testing.assert_array_equal(
            mask, expected_mask, err_msg=f"Padding mask ({settings})"
        )


if __name__ == "__main__":
    main()
