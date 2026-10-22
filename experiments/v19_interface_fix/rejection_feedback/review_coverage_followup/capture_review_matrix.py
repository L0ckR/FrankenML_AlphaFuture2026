#!/usr/bin/env python3
"""Run metadata/mock-provider matrix against an explicit source checkout."""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import unittest


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    source=args.source_root.resolve()
    sys.path[:0]=[str(source/'src'),str(source/'tests')]
    test_file=Path(__file__).with_name('test_rejection_review_coverage_v19.py')
    spec=importlib.util.spec_from_file_location('coverage_matrix_test',test_file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(
        unittest.TestLoader().loadTestsFromTestCase(module.RejectionReviewCoverageTests))
    args.output.write_text(json.dumps({
        'scope':'Synthetic metadata and mocked SDK only; no API/models/data/labels.',
        'source_root':str(source),
        'context_sha256':hashlib.sha256((source/'src/frankenml_context.py').read_bytes()).hexdigest(),
        'tests_passed':result.wasSuccessful(),'test_log':stream.getvalue(),
        'wire_matrix':module.RejectionReviewCoverageTests.wire_summaries},ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'tests_passed':result.wasSuccessful(),
                      'cases':len(module.RejectionReviewCoverageTests.wire_summaries)}))


if __name__=='__main__':
    main()
