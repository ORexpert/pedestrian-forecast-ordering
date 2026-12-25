"""Verify zero-window days excluded from the contiguous day index."""
from fetch import empty,D
from parse import match
import csv
with (D/'empty.csv').open('w') as file:
    wr=csv.writer(file)
    wr.writerow(['clip','source_tracks','matched','unmatched','eligible'])
    for d in empty:
        rows,metadata=match(d)
        assert not rows
        wr.writerow(metadata)
