"""Process incident transitions without loading the model or blocking ingestion."""

import argparse
import logging
import time

from lens.settings import Settings
from lens.storage.database import make_engine
from lens.storage.incidents import IncidentProcessor
from lens.storage.ingestion import BatchStore


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    engine = make_engine(Settings.from_env())
    try:
        if not BatchStore(engine).ready():
            raise ValueError("Migrate the database before starting incident processing")
        processor = IncidentProcessor(engine)
        while True:
            try:
                if processor.process_once():
                    continue
                if args.once:
                    return 0
            except Exception as error:
                logging.error("Incident transaction rolled back: %s", type(error).__name__)
                if args.once:
                    return 1
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
