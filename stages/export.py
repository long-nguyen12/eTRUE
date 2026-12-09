import logging

from stages.runner import progress_bar
from utils.files import read_json
from utils.records import sidecar_path
from utils.results import write_readable_result

log = logging.getLogger("etrue")


def run(records, output):
    for record in progress_bar(records, desc="export"):
        write_readable_result(read_json(sidecar_path(output, record["claim_id"])), output)
    log.info("exported %d readable results", len(records))
