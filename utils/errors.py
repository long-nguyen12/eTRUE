class StopRun(Exception):
    """A failure every remaining record would hit, such as an exhausted or rejected API key.

    It is never recorded per record: the run stops so the cause can be fixed (for example a
    new API key), and --resume then continues with the records that were not finished.
    """


def optional_result(errors, label, operation):
    try:
        return operation()
    except (ImportError, StopRun):
        # A missing library or an unusable API key is a setup error: stop the run instead of
        # recording it for every record.
        raise
    except Exception as error:
        errors.append(label + ": " + str(error))
        return None
