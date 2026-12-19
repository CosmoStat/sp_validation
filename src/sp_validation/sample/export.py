"""What a calibrated sample's header carries, as files of their own.

    python -m sp_validation.sample.export record <sample> <out.json>
    python -m sp_validation.sample.export weight-table <sample> <out.fits>

``<sample>`` is a release directory (catalogs/calibrated/ inside) or its .tar
(:mod:`sp_validation.bundle`); only the header is read.
"""

import argparse
import json

from .. import bundle, io, response

PROPERTIES = "catalogs/calibrated/hats.properties"


def record(sample):
    """The calibration record in the header of the sample ``sample``."""
    with bundle.reading(sample, members=[PROPERTIES]) as release:
        return io.read_record(release / "catalogs" / "calibrated")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=("record", "weight-table"))
    parser.add_argument("sample")
    parser.add_argument("out")
    args = parser.parse_args(argv)
    found = record(args.sample)
    if args.what == "record":
        with open(args.out, "w") as out:
            json.dump(found, out, indent=2)
    else:
        response.write_table(args.out, response.table_from_dict(found["weight_table"]))


if __name__ == "__main__":
    main()
